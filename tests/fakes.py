"""Stand-ins for llama-server and Hugging Face, shared by the tests."""

import hashlib
import json
import threading
from pathlib import Path
from typing import ClassVar

import httpx

from local_llm.asr.protocols import Fixed, Samples, Span, Word
from local_llm.config import Config
from local_llm.engine import Launch
from local_llm.registry import ModelEntry

SLEEPER = ["python3", "-c", "import time; time.sleep(3600)"]


def config(root: Path, idle_s: float = 900) -> Config:
    return Config(
        state=root / ".cache",
        llama_server="llama-server",
        host="127.0.0.1",
        port=0,
        server_port=1,
        default_model="tiny",
        slots=2,
        ctx_per_slot=4096,
        kv_type="q8_0",
        idle_unload_s=idle_s,
        slot_cache_gb=1,
        drift_max_distance=0.1,
        fit_margin_gb=3,
        seams={
            "budget": {"use": "fixed", "gb": 52},
            "engine": {"use": "llama-server"},
            "progress": {"use": "slots"},
            "prefix": {"use": "chain", "min_chars": 2048},
        },
    )


class FakeEngine:
    """Starts a sleeping process in place of llama-server; records each launch."""

    health_path = "/health"

    def __init__(self) -> None:
        self.started: list[tuple[ModelEntry, int]] = []

    def launch(self, cfg: Config, entry: ModelEntry, port: int) -> Launch:
        self.started.append((entry, port))
        return Launch(SLEEPER)


class FakeBudget:
    """A budget from outside the package, as a dotted path names it."""

    def __init__(self, bytes_: int = 7) -> None:
        self.value = bytes_

    def bytes(self) -> int:
        return self.value


def _text(content: object) -> str:
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") for p in content)
    return content if isinstance(content, str) else ""


def render(body: dict) -> str:
    """Qwen4's chat template in outline: effort and tools in one system turn, then the messages."""
    out = f"<|im_start|>system\nReasoning effort is set to {body.get('reasoning_effort', 'high')}."
    if body.get("tools"):
        tools = "\n".join(json.dumps(t, sort_keys=True) for t in body["tools"])
        out += f"\n\n# Tools\n<tools>\n{tools}\n</tools>"
    out += "<|im_end|>\n"
    for m in body["messages"]:
        out += f"<|im_start|>{m['role']}\n{_text(m.get('content'))}<|im_end|>\n"
    return out + "<|im_start|>assistant\n"


class FakeLlama:
    """Records what the proxy asks of llama-server; replies carry llama.cpp's timings."""

    def __init__(self, slots_dir: Path | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.generations: list[dict] = []
        self.prefills: list[str] = []  # prompts read with n_predict 0
        self.renders: list[str] = []  # Chat Completions prompts, as the template renders them
        self.slots_dir = slots_dir  # where a save writes its file, as --slot-save-path does
        self.restored: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/slots" and request.method == "GET":
            return httpx.Response(200, json=[{"id": i, "is_processing": False} for i in range(2)])
        if path.endswith(("/input_tokens", "/count_tokens")):
            return httpx.Response(200, json={"input_tokens": 1000})
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": render(json.loads(request.content))})
        if path == "/tokenize":
            return httpx.Response(
                200, json={"tokens": [ord(c) for c in json.loads(request.content)["content"]]}
            )
        if path == "/completion":
            body = json.loads(request.content)
            assert body["n_predict"] == 0
            self.calls.append((path, "prefill"))
            self.prefills.append(body["prompt"])
            return httpx.Response(
                200, json={"content": "", "tokens_evaluated": len(body["prompt"])}
            )
        if path.startswith("/slots/"):
            action = request.url.params["action"]
            self.calls.append((path, action))
            if action == "restore":
                self.restored.append(json.loads(request.content)["filename"])
            if action == "save" and self.slots_dir:
                self.slots_dir.mkdir(parents=True, exist_ok=True)
                (self.slots_dir / json.loads(request.content)["filename"]).write_bytes(b"s")
            return httpx.Response(200, json={"n_saved": 7, "n_restored": 7})
        if path in ("/v1/chat/completions", "/v1/messages"):
            self.generations.append(json.loads(request.content))
            if path == "/v1/chat/completions":
                self.renders.append(render(self.generations[-1]))
            assert "authorization" not in request.headers  # the token stays with the proxy
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "pong"}}],
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": 100,
                        "prompt_ms": 250.0,
                        "predicted_n": 40,
                        "predicted_ms": 1000.0,
                    },
                },
            )
        return httpx.Response(200, json={"path": path})


class FakeHub:
    """A repo with files whose sha256 the tree API reports; a search returns `hits` as given; with
    `cdn`, a download redirects to that host, as Hugging Face's large files do."""

    def __init__(
        self,
        files: dict[str, bytes],
        commit: str = "c0ffee",
        hits: list[dict] | None = None,
        cdn: str | None = None,
    ) -> None:
        self.files = files
        self.commit = commit
        self.hits = hits or []
        self.cdn = cdn
        self.downloads = 0
        self.searches: list[httpx.QueryParams] = []
        self.trees = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/models":
            self.searches.append(request.url.params)
            return httpx.Response(200, json=self.hits)
        if self.cdn and "/resolve/" in path and request.url.host != self.cdn:
            return httpx.Response(302, headers={"location": f"https://{self.cdn}{path}"})
        if "/revision/" in path:
            return httpx.Response(200, json={"sha": self.commit})
        if "/tree/" in path:
            self.trees += 1
            folder = path.split(f"/tree/{self.commit}", 1)[1].strip("/")
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": p,
                        "size": len(b),
                        "lfs": {"oid": hashlib.sha256(b).hexdigest()},
                    }
                    for p, b in self.files.items()
                    if (p.rsplit("/", 1)[0] if "/" in p else "") == folder
                ],
            )
        if "/resolve/" in path:
            self.downloads += 1
            name = path.split(f"/resolve/{self.commit}/", 1)[1]
            data = self.files[name]
            start = int(request.headers.get("range", "bytes=0-")[6:].split("-")[0])
            return httpx.Response(206 if start else 200, content=data[start:])
        return httpx.Response(404)


class Counting:
    """A recogniser that hears how many samples came: "<n>", and "<n>." once finished."""

    instances: ClassVar[list["Counting"]] = []

    def __init__(self, model: object = None, suffix: str = ".", state: Path | None = None) -> None:
        self.model, self.suffix, self.state = model, suffix, state
        self.starts: list[tuple[str, ...]] = []
        self.closes = 0
        Counting.instances.append(self)

    def start(self, words: tuple[str, ...] = ()) -> "Heard":
        self.starts.append(words)
        return Heard(self.suffix)

    def close(self) -> None:
        self.closes += 1


class Heard:
    def __init__(self, suffix: str) -> None:
        self.n, self.suffix, self.closed = 0, suffix, False

    def accept(self, samples: Samples) -> str:
        self.n += len(samples)
        return str(self.n)

    def finish(self) -> str:
        return f"{self.n}{self.suffix}"

    def close(self) -> None:
        self.closed = True


class Pacing:
    """A Counting recogniser whose utterances record the pause and draft the stream set."""

    paced: ClassVar[list[tuple[float | None, float | None]]] = []

    def __init__(self, model: object = None) -> None:
        self.model = model

    def start(self, words: tuple[str, ...] = ()) -> "Paces":
        return Paces("")

    def close(self) -> None:
        pass


class Paces(Heard):
    def pace(self, pause: float | None, draft: float | None) -> None:
        Pacing.paced.append((pause, draft))


class Saying:
    """A recogniser that hears `says`, a space-separated text, every word at `logp`; its frames
    are only counted."""

    def __init__(self, says: str = "", logp: float = 0.0) -> None:
        self.says, self.logp = says, logp
        self.wanted: list[tuple[bool, bool]] = []

    def want(self, timestamps: bool, probabilities: bool) -> None:
        self.wanted.append((timestamps, probabilities))

    def start(self, words: tuple[str, ...] = ()) -> "Said":
        return Said([Word(w, i, i + 1, self.logp) for i, w in enumerate(self.says.split())])

    def close(self) -> None:
        pass


class Said(Heard):
    def __init__(self, words: list[Word]) -> None:
        super().__init__("")
        self._words = tuple(words)

    def finish(self) -> str:
        return " ".join(w.text for w in self._words)

    def words(self) -> tuple[Word, ...]:
        return self._words


class Upper:
    """A postprocess: upper-cases the text, marking every word it changed."""

    def __init__(self, state: Path | None = None) -> None:
        self.state = state

    def apply(self, text: str) -> Fixed:
        return Fixed(text.upper(), (Span(0, len(text), text, False),) if text else ())


class Lingual(Counting):
    """A Counting recogniser with tinyasr's en-ru-uk language choice."""

    def __init__(self, state: Path | None = None) -> None:
        super().__init__(state=state)
        self.codes: tuple[str, ...] = ("ru",)

    def languages(self) -> tuple[str, ...]:
        return self.codes

    def known_languages(self) -> tuple[str, ...]:
        return ("en", "ru", "uk")

    def set_languages(self, codes: tuple[str, ...]) -> None:
        if not codes or set(codes) - set(self.known_languages()):
            raise ValueError(f"languages {list(codes)}: one or more of en, ru, uk")
        self.codes = codes


class Gated:
    """A postprocess whose first call waits for `opened`: frames sent meanwhile queue up."""

    opened: ClassVar[threading.Event] = threading.Event()
    calls: ClassVar[list[str]] = []

    def __init__(self, state: Path | None = None) -> None:
        self.state = state

    def apply(self, text: str) -> Fixed:
        if not Gated.calls:
            Gated.opened.wait(5)
        Gated.calls.append(text)
        return Fixed(text)
