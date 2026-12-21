"""The llama-server process: started on demand, stopped once idle with nothing in flight."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from .engine import Launch

log = logging.getLogger(__name__)


class BusyError(RuntimeError):
    """A switch or unload would cut off requests in flight."""


class LoadError(RuntimeError):
    """llama-server exited or never became healthy."""


class Status(TypedDict):
    loaded: bool
    model: str | None
    pid: int | None
    inflight: int
    idle_s: int
    unload_in_s: int | None  # None while loaded with requests in flight, unloaded, or never


class Supervisor:
    """One lock covers the process and the in-flight count, so the reaper never stops a server
    a request has just claimed."""

    def __init__(
        self,
        command: Callable[[str], Launch],
        healthy: Callable[[], Awaitable[bool]],
        idle_s: float,
        log_path: Path,
        on_stop: Callable[[], None],
        load_timeout_s: float = 600,  # a cold mmap of 36 GB from SSD
    ) -> None:
        self._command = command
        self._healthy = healthy
        self._idle_s = idle_s
        self._log_path = log_path
        self._on_stop = on_stop
        self._load_timeout_s = load_timeout_s
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self.model: str | None = None
        self.inflight = 0
        self._last_used = time.monotonic()

    def loaded(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def _start(self, model: str) -> None:
        await self._stop()
        log.info("loading %s", model)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            launch = self._command(model)
        except ValueError as e:  # unknown or not yet downloaded
            raise LoadError(str(e)) from e
        with self._log_path.open("ab") as out:
            proc = await asyncio.create_subprocess_exec(
                *launch.argv, stdout=out, stderr=out, env=os.environ | launch.env
            )
        self._proc, self.model = proc, model
        deadline = time.monotonic() + self._load_timeout_s
        while not await self._healthy():
            if proc.returncode is not None:
                self._proc = self.model = None
                raise LoadError(f"llama-server exited {proc.returncode}, see {self._log_path}")
            if time.monotonic() > deadline:
                await self._stop()
                raise LoadError(f"llama-server not healthy after {self._load_timeout_s:.0f} s")
            await asyncio.sleep(1)
        self._last_used = time.monotonic()
        log.info("loaded %s, pid %d", model, proc.pid)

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
        self._proc = self.model = None
        self._on_stop()
        log.info("unloaded")
        return True

    async def load(self, model: str) -> None:
        async with self._lock:
            if self.loaded() and self.model == model:
                return
            if self.inflight:
                raise BusyError(f"{self.inflight} requests in flight")
            await self._start(model)

    async def unload(self, force: bool = False) -> bool:
        async with self._lock:
            if self.inflight and not force:
                raise BusyError(f"{self.inflight} requests in flight")
            return await self._stop()

    async def begin(self, default_model: str) -> None:
        """Claim the server for one request, loading it if needed."""
        async with self._lock:
            self.inflight += 1
            if self.loaded():
                return
            try:
                await self._start(default_model)
            except BaseException:
                self.inflight -= 1
                raise

    async def end(self) -> None:
        async with self._lock:
            self.inflight -= 1
            self._last_used = time.monotonic()

    async def reap_once(self, allowed: bool = True) -> None:
        """`allowed`: whether idleness may unload it now (a kept model, outside its windows, not)."""
        async with self._lock:
            if self._proc is not None and self._proc.returncode is not None:
                log.warning("llama-server exited %s on its own", self._proc.returncode)
                self._proc = self.model = None
                self._on_stop()
            idle = time.monotonic() - self._last_used
            if allowed and self.loaded() and not self.inflight and 0 < self._idle_s < idle:
                log.info("idle %.0f s, over idle_unload_minutes: unloading", idle)
                await self._stop()

    def status(self) -> Status:
        loaded = self.loaded()
        idle = time.monotonic() - self._last_used
        counting = loaded and self._idle_s > 0 and not self.inflight
        return Status(
            loaded=loaded,
            model=self.model,
            pid=self._proc.pid if loaded and self._proc else None,
            inflight=self.inflight,
            idle_s=round(idle),
            unload_in_s=max(0, round(self._idle_s - idle)) if counting else None,
        )
