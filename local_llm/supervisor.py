"""The llama-server process: started on demand, stopped once idle with nothing in flight."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypedDict

from .weights import WEIGHT_SUFFIXES

log = logging.getLogger(__name__)


class BusyError(RuntimeError):
    """A switch or unload would cut off requests in flight."""


class LoadError(RuntimeError):
    """llama-server exited or never became healthy."""


class Status(TypedDict):
    loaded: bool
    quant: str | None
    pid: int | None
    inflight: int
    idle_s: int
    unload_in_s: int | None  # None while loaded with requests in flight, unloaded, or never


class Supervisor:
    """One lock covers the process and the in-flight count, so the reaper never stops a server
    a request has just claimed."""

    def __init__(
        self,
        command: Callable[[str], list[str]],
        healthy: Callable[[], Awaitable[bool]],
        idle_s: float,
        env: dict[str, str],
        log_path: Path,
        on_stop: Callable[[], None],
        load_timeout_s: float = 600,  # a cold mmap of 36 GB from SSD
    ) -> None:
        self._command = command
        self._healthy = healthy
        self._idle_s = idle_s
        self._env = env
        self._log_path = log_path
        self._on_stop = on_stop
        self._load_timeout_s = load_timeout_s
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self.quant: str | None = None
        self.inflight = 0
        self._last_used = time.monotonic()

    def loaded(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def _start(self, quant: str) -> None:
        await self._stop()
        log.info("loading %s", quant)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("ab") as out:
            proc = await asyncio.create_subprocess_exec(
                *self._command(quant), env=os.environ | self._env, stdout=out, stderr=out
            )
        self._proc, self.quant = proc, quant
        deadline = time.monotonic() + self._load_timeout_s
        while not await self._healthy():
            if proc.returncode is not None:
                self._proc = self.quant = None
                raise LoadError(f"llama-server exited {proc.returncode}, see {self._log_path}")
            if time.monotonic() > deadline:
                await self._stop()
                raise LoadError(f"llama-server not healthy after {self._load_timeout_s:.0f} s")
            await asyncio.sleep(1)
        self._last_used = time.monotonic()
        log.info("loaded %s, pid %d", quant, proc.pid)

    async def _stop(self) -> bool:
        proc = self._proc
        if proc is None:
            return False
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 60)
            except TimeoutError:
                proc.kill()
                await proc.wait()
        self._proc = self.quant = None
        self._on_stop()
        log.info("unloaded")
        return True

    async def load(self, quant: str) -> None:
        async with self._lock:
            if self.loaded() and self.quant == quant:
                return
            if self.inflight:
                raise BusyError(f"{self.inflight} requests in flight")
            await self._start(quant)

    async def unload(self, force: bool = False) -> bool:
        async with self._lock:
            if self.inflight and not force:
                raise BusyError(f"{self.inflight} requests in flight")
            return await self._stop()

    async def begin(self, default_quant: str) -> None:
        """Claim the server for one request, loading it if needed."""
        async with self._lock:
            self.inflight += 1
            if self.loaded():
                return
            try:
                await self._start(default_quant)
            except BaseException:
                self.inflight -= 1
                raise

    async def end(self) -> None:
        async with self._lock:
            self.inflight -= 1
            self._last_used = time.monotonic()

    async def reap_once(self) -> None:
        async with self._lock:
            if self._proc is not None and self._proc.returncode is not None:
                log.warning("llama-server exited %s on its own", self._proc.returncode)
                self._proc = self.quant = None
                self._on_stop()
            idle = time.monotonic() - self._last_used
            if self.loaded() and not self.inflight and 0 < self._idle_s < idle:
                log.info("idle %.0f s, over idle_unload_minutes: unloading", idle)
                await self._stop()

    async def run_reaper(self, every_s: float) -> None:
        while True:
            await asyncio.sleep(every_s)
            await self.reap_once()

    async def files_in_use(self) -> set[Path]:
        """The weight files on the running server's command line."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return set()
        ps = await asyncio.create_subprocess_exec(
            "ps", "-o", "command=", "-p", str(proc.pid), stdout=asyncio.subprocess.PIPE
        )
        out, _ = await ps.communicate()
        return {Path(t).resolve() for t in out.decode().split() if t.endswith(WEIGHT_SUFFIXES)}

    def status(self) -> Status:
        loaded = self.loaded()
        idle = time.monotonic() - self._last_used
        counting = loaded and self._idle_s > 0 and not self.inflight
        return Status(
            loaded=loaded,
            quant=self.quant,
            pid=self._proc.pid if loaded and self._proc else None,
            inflight=self.inflight,
            idle_s=round(idle),
            unload_in_s=max(0, round(self._idle_s - idle)) if counting else None,
        )
