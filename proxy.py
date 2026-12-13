"""Slot proxy in front of llama-server: many conversations, few compute slots, each idle
conversation's state on SSD.

A conversation is keyed by its system prompt and first user message. A turn waits for a free
slot, restores the conversation's slot file unless the slot still holds it, pins `id_slot`,
streams the reply through, then saves the slot back to its file. Files are LRU-evicted past a
byte cap: an evicted conversation only pays a cold prefill.

The proxy also owns llama-server: it starts serve.sh on the first request and stops it after
the configured idle time, so the weights hold memory only while used. Calls through
`tailscale serve` must carry the token in .cache/token; local callers need none.

python3 proxy.py [--config config.toml] [--dump-dir DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import logging
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

log = logging.getLogger("proxy")
Json = dict[str, Any]
GENERATION_PATHS = (
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/completions",
    "/completion",
    "/v1/messages",
)
ROOT = Path(__file__).resolve().parent
MODEL_SUFFIXES = (".gguf", ".gguf_file")
LOAD_TIMEOUT_S = 600  # a cold mmap of 36 GB from SSD
REAP_EVERY_S = 30.0


class Slots:
    """Free-slot queue with affinity: a conversation goes back to the slot that last served
    it, whose state is then current and needs no restore."""

    def __init__(self, n: int) -> None:
        self.free = list(range(n))
        self.latest: dict[str, int] = {}  # conversation -> the slot holding its newest state
        self.cv = threading.Condition()

    def acquire(self, key: str | None) -> tuple[int, bool]:
        """The slot and whether it already holds the conversation's newest state."""
        with self.cv:
            while not self.free:
                self.cv.wait()
            wanted = self.latest.get(key) if key else None
            if wanted in self.free:
                self.free.remove(wanted)
                return wanted, True
            slot = self.free.pop(0)
            for k, held in list(self.latest.items()):
                if held == slot:
                    del self.latest[k]
            if key:
                self.latest[key] = slot
            return slot, False

    def release(self, slot: int) -> None:
        with self.cv:
            self.free.append(slot)
            self.cv.notify()

    def forget(self) -> None:
        """A stopped server holds no state: every next turn restores from its file."""
        with self.cv:
            self.latest.clear()


class Store:
    """Slot files under llama-server's --slot-save-path, LRU by mtime under a byte cap."""

    def __init__(self, directory: Path, cap_bytes: int) -> None:
        self.dir = directory
        self.cap = cap_bytes
        self.lock = threading.Lock()

    def has(self, name: str) -> bool:
        return (self.dir / name).exists()

    def touch(self, name: str) -> None:
        os.utime(self.dir / name)

    def evict(self) -> None:
        with self.lock:
            files = sorted(self.dir.glob("*.bin"), key=lambda p: p.stat().st_mtime)
            total = sum(p.stat().st_size for p in files)
            while total > self.cap and files:
                victim = files.pop(0)
                total -= victim.stat().st_size
                victim.unlink()
                log.info("evicted %s", victim.name)


def conversation_key(body: Json) -> str | None:
    """System prompt and first user message; None for a request with neither."""
    parts: list[str] = []
    if body.get("system"):  # Anthropic Messages keep the system prompt outside the messages
        parts.append(json.dumps(body["system"], sort_keys=True))
    if "messages" in body:
        for m in cast(list[Json], body["messages"]):
            if m.get("role") in ("system", "developer", "user"):
                parts.append(json.dumps(m.get("content"), sort_keys=True))
                if m.get("role") == "user":
                    break
    elif "input" in body:
        if body.get("instructions"):
            parts.append(body["instructions"])
        raw_input = body["input"]
        items: list[Json] = (
            raw_input if isinstance(raw_input, list) else [{"content": raw_input, "role": "user"}]
        )
        for m in items:
            if m.get("role") in ("system", "developer", "user"):
                parts.append(json.dumps(m.get("content"), sort_keys=True))
                if m.get("role") == "user":
                    break
    if not parts:
        return None
    return hashlib.sha256("\x1e".join(parts).encode()).hexdigest()[:32] + ".bin"


def normalize_responses_input(body: Json) -> None:
    """llama-server's Responses endpoint takes message content only as an array of parts;
    opencode sends plain strings, untyped assistant messages, and reasoning items with no
    content at all."""
    if not isinstance(body.get("input"), list):
        return
    kept: list[Json] = []
    for item in cast(list[Json], body["input"]):
        content = item.get("content")
        if "role" in item:
            item.setdefault("type", "message")
        if isinstance(content, str):
            part = "output_text" if item.get("role") == "assistant" else "input_text"
            item["content"] = [{"type": part, "text": content}]
        elif item.get("type") == "reasoning" and not isinstance(content, list):
            continue  # an earlier turn's thinking, echoed back empty: nothing to replay
        kept.append(item)
    body["input"] = kept



@dataclass(frozen=True)
class Config:
    """config.toml; its comments say what each value means."""

    host: str
    port: int
    slot_cache_gb: float
    upstream: str
    quant: str
    slots: int
    idle_unload_s: float
    env: dict[str, str]

    @staticmethod
    def load(path: Path) -> Config:
        raw = tomllib.loads(path.read_text())
        proxy, model = raw["proxy"], raw["model"]
        return Config(
            host=proxy["host"],
            port=proxy["port"],
            slot_cache_gb=proxy["slot_cache_gb"],
            upstream=model["upstream"],
            quant=model["quant"],
            slots=model["slots"],
            idle_unload_s=model["idle_unload_minutes"] * 60,
            env={k: str(v) for k, v in model.get("env", {}).items()},
        )


class Supervisor:
    """Owns the llama-server process: started on demand, stopped once idle with nothing in
    flight. One lock covers the process and the in-flight count, so the reaper never stops a
    server a request has just claimed."""

    def __init__(
        self,
        command: Callable[[str], list[str]],
        health_url: str,
        idle_s: float,
        env: dict[str, str],
        log_path: Path,
        on_stop: Callable[[], None],
    ) -> None:
        self.command = command
        self.health_url = health_url
        self.idle_s = idle_s
        self.env = env
        self.log_path = log_path
        self.on_stop = on_stop
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[bytes] | None = None
        self.quant: str | None = None
        self.inflight = 0
        self.last_used = time.time()

    def loaded(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _healthy(self) -> bool:
        up = urlparse(self.health_url)
        try:
            conn = http.client.HTTPConnection(up.hostname or "127.0.0.1", up.port or 80, timeout=3)
            conn.request("GET", up.path)
            ok = conn.getresponse().status == HTTPStatus.OK
            conn.close()
            return ok
        except OSError:
            return False

    def _start_locked(self, quant: str) -> None:
        self._stop_locked()
        log.info("loading %s", quant)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as out:
            self.proc = subprocess.Popen(
                self.command(quant), env=os.environ | self.env, stdout=out, stderr=out
            )
        self.quant = quant
        deadline = time.time() + LOAD_TIMEOUT_S
        while not self._healthy():
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.proc = self.quant = None
                raise RuntimeError(f"llama-server exited {code}, see {self.log_path}")
            if time.time() > deadline:
                self._stop_locked()
                raise RuntimeError(f"llama-server not healthy after {LOAD_TIMEOUT_S} s")
            time.sleep(1)
        self.last_used = time.time()
        log.info("loaded %s, pid %d", quant, self.proc.pid)

    def _stop_locked(self) -> bool:
        if self.proc is None:
            return False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = self.quant = None
        self.on_stop()
        log.info("unloaded")
        return True

    def load(self, quant: str) -> None:
        """Start, or switch to another quant; refused while a turn would be cut off."""
        with self.lock:
            if self.loaded() and self.quant == quant:
                return
            if self.inflight:
                raise BusyError(f"{self.inflight} requests in flight")
            self._start_locked(quant)

    def unload(self) -> bool:
        with self.lock:
            if self.inflight:
                raise BusyError(f"{self.inflight} requests in flight")
            return self._stop_locked()

    def begin(self, default_quant: str) -> None:
        """Claim the server for one request, loading it if needed."""
        with self.lock:
            self.inflight += 1
            if self.loaded():
                return
            try:
                self._start_locked(self.quant or default_quant)
            except Exception:
                self.inflight -= 1
                raise

    def end(self) -> None:
        with self.lock:
            self.inflight -= 1
            self.last_used = time.time()

    def reap_once(self) -> None:
        with self.lock:
            if self.proc is not None and self.proc.poll() is not None:
                log.warning("llama-server exited %s on its own", self.proc.returncode)
                self.proc = self.quant = None
                self.on_stop()
            idle = time.time() - self.last_used
            if self.loaded() and not self.inflight and 0 < self.idle_s < idle:
                log.info("idle %.0f s, over idle_unload_minutes: unloading", idle)
                self._stop_locked()

    def reap_forever(self) -> None:
        while True:
            time.sleep(REAP_EVERY_S)
            self.reap_once()

    def files_in_use(self) -> set[Path]:
        """The weight files on the running server's command line."""
        if not self.loaded() or self.proc is None:
            return set()
        cmd = subprocess.run(
            ["ps", "-o", "command=", "-p", str(self.proc.pid)], capture_output=True, text=True
        ).stdout
        return {Path(t).resolve() for t in cmd.split() if t.endswith(MODEL_SUFFIXES)}

    def status(self) -> Json:
        with self.lock:
            loaded = self.loaded()
            idle = time.time() - self.last_used
            return {
                "loaded": loaded,
                "quant": self.quant,
                "pid": self.proc.pid if loaded and self.proc else None,
                "inflight": self.inflight,
                "idle_s": round(idle),
                "unload_in_s": max(0, round(self.idle_s - idle))
                if loaded and self.idle_s and not self.inflight
                else None,
            }


class BusyError(RuntimeError):
    pass


def list_models(root: Path, in_use: set[Path]) -> list[Json]:
    return [
        {
            "path": str(f.relative_to(root)),
            "bytes": f.stat().st_size,
            "loaded": f.resolve() in in_use,
        }
        for f in sorted(root.rglob("*"))
        if f.is_file() and f.name.endswith(MODEL_SUFFIXES)
    ]


def is_remote(headers: Message) -> bool:
    """`tailscale serve` connects over loopback and adds X-Forwarded-For and Tailscale-*
    headers; local callers (this Mac, the cluster relay's Docker client) send none."""
    return headers.get("X-Forwarded-For") is not None or any(
        k.lower().startswith("tailscale-") for k in headers.keys()
    )


def presented_token(headers: Message) -> str:
    """OpenAI clients send a bearer token, Anthropic clients `x-api-key`."""
    auth = headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (headers.get("x-api-key") or "").strip()


def load_token(path: Path) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(32) + "\n")
        path.chmod(0o600)
        log.info("new token in %s", path)
    return path.read_text().strip()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    slots: Slots
    store: Store
    upstream: tuple[str, int]
    model: Supervisor
    cfg: Config
    token: str
    models_root: Path
    dump_dir: Path | None = None  # every generation request, for reading a harness's shapes

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        log.debug(format, *args)

    def _json(self, status: int, obj: object) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        if not is_remote(self.headers):
            return True
        if hmac.compare_digest(presented_token(self.headers), self.token):
            return True
        log.warning("refused %s %s from %s", self.command, self.path,
                    self.headers.get("X-Forwarded-For"))
        self._json(HTTPStatus.UNAUTHORIZED, {"error": "token required"})
        return False

    def _upstream(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(*self.upstream, timeout=3600)

    def _slot_action(self, slot: int, action: str, filename: str | None = None) -> Json:
        conn = self._upstream()
        body = json.dumps({"filename": filename} if filename else {}).encode()
        path = f"/slots/{slot}?action={action}"
        conn.request("POST", path, body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        if resp.status != HTTPStatus.OK:
            log.warning("slot %d %s -> %d %s", slot, action, resp.status, data[:200])
            return {}
        return cast(Json, json.loads(data or b"{}"))

    def _forward(self, method: str, body: bytes | None) -> None:
        conn = self._upstream()
        dropped = ("host", "content-length", "transfer-encoding", "authorization", "x-api-key")
        headers = {k: v for k, v in self.headers.items() if k.lower() not in dropped}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(method, self.path, body, headers)
        resp = conn.getresponse()
        if resp.status >= HTTPStatus.BAD_REQUEST and body:
            dump = ROOT / ".cache" / "logs" / f"rejected_{int(time.time())}_{resp.status}.json"
            dump.write_bytes(body)
            log.warning("upstream %d, request kept in %s", resp.status, dump)
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while chunk := resp.read1(65536):
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        conn.close()

    def _claimed(self, run: Callable[[], None]) -> None:
        """Run a request against llama-server, loading it first if it is unloaded."""
        try:
            self.model.begin(self.cfg.quant)
        except RuntimeError as e:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(e)})
            return
        try:
            run()
        finally:
            self.model.end()

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        path = urlparse(self.path).path
        if path == "/health":  # answered here, so a probe never loads the weights
            self._json(HTTPStatus.OK, {"status": "ok", "loaded": self.model.loaded()})
        elif path == "/admin/status":
            self._json(HTTPStatus.OK, self.model.status())
        elif path == "/admin/models":
            in_use = self.model.files_in_use()
            self._json(HTTPStatus.OK, {"models": list_models(self.models_root, in_use)})
        else:
            self._claimed(lambda: self._forward("GET", None))

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        path = urlparse(self.path).path
        if path == "/admin/load":
            quant = json.loads(raw or b"{}").get("quant", self.cfg.quant)
            try:
                self.model.load(quant)
            except BusyError as e:
                self._json(HTTPStatus.CONFLICT, {"error": str(e)})
                return
            except RuntimeError as e:
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(e)})
                return
            self._json(HTTPStatus.OK, self.model.status())
        elif path == "/admin/unload":
            try:
                self.model.unload()
            except BusyError as e:
                self._json(HTTPStatus.CONFLICT, {"error": str(e)})
                return
            self._json(HTTPStatus.OK, self.model.status())
        elif path in GENERATION_PATHS:
            self._claimed(lambda: self._generate(raw))
        else:
            self._claimed(lambda: self._forward("POST", raw))

    def _generate(self, raw: bytes) -> None:
        body = cast(Json, json.loads(raw))
        normalize_responses_input(body)
        key = conversation_key(body)
        if self.dump_dir is not None:
            stamp = f"{time.time():.3f}_{(key or 'nokey')[:8]}.json"
            (self.dump_dir / stamp).write_text(json.dumps(body, indent=1))
        t0 = time.time()
        slot, current = self.slots.acquire(key)
        waited = time.time() - t0
        try:
            restored = None
            if not current:
                if key and self.store.has(key):
                    restored = self._slot_action(slot, "restore", key).get("n_restored")
                    self.store.touch(key)
                if restored is None:  # no file, or one the server refused: start clean
                    self._slot_action(slot, "erase")
            body["id_slot"] = slot
            t1 = time.time()
            self._forward("POST", json.dumps(body).encode())
            saved = self._slot_action(slot, "save", key).get("n_saved") if key else None
            log.info(
                "slot %d key %s wait %.1fs restored %s gen %.1fs saved %s",
                slot,
                (key or "-")[:8],
                waited,
                restored,
                time.time() - t1,
                saved,
            )
        finally:
            self.slots.release(slot)
        self.store.evict()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.toml")
    p.add_argument("--dump-dir", type=Path, default=None, help="Write every request here")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config.load(args.config)
    cache = ROOT / ".cache"
    up = urlparse(cfg.upstream)
    slots = Slots(cfg.slots)
    model = Supervisor(
        command=lambda quant: [str(ROOT / "serve.sh"), quant, str(cfg.slots)],
        health_url=cfg.upstream + "/health",
        idle_s=cfg.idle_unload_s,
        env=cfg.env,
        log_path=cache / "logs" / "serve.out",
        on_stop=slots.forget,
    )
    Handler.slots = slots
    Handler.store = Store(cache / "slots", int(cfg.slot_cache_gb * 2**30))
    Handler.upstream = (up.hostname or "127.0.0.1", up.port or 80)
    Handler.model = model
    Handler.cfg = cfg
    Handler.token = load_token(cache / "token")
    Handler.models_root = cache / "models"
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        Handler.dump_dir = args.dump_dir

    def shutdown(signum: int, frame: object) -> None:
        with model.lock:
            model._stop_locked()  # never leave the weights resident behind a dead proxy
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    threading.Thread(target=model.reap_forever, daemon=True).start()
    server = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    server.daemon_threads = True
    log.info(
        "listening on %s:%d, %d slots, unload after %.0f min idle",
        cfg.host,
        cfg.port,
        cfg.slots,
        cfg.idle_unload_s / 60,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
