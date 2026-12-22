"""One llama-server per loaded model, with the slots, saved states and live view the proxy keeps
for it; a request goes to the model it names. Kept models stay loaded beside the others; the rest
take turns, one at a time, as the memory of the serving Mac allows."""

from __future__ import annotations

import asyncio
import datetime
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace

import httpx

from .config import Config, Server
from .engine import Engine
from .kept import Kept, Kind
from .launch import server_log, server_params, slots_dir
from .live import Live
from .meter import Timing
from .prefixes import Prefix
from .progress import Progress
from .registry import ModelEntry, Registry, RegistryError
from .slots import SlotQueue, SlotStore
from .speed import SpeedStats
from .supervisor import BusyError, LoadError, Supervisor
from .turns import Turns
from .upstream import LlamaClient

log = logging.getLogger(__name__)


@dataclass
class Backend:
    name: str
    port: int
    server: Server
    client: LlamaClient
    supervisor: Supervisor
    slots: SlotQueue
    store: SlotStore
    live: Live
    turns: Turns

    def loaded(self) -> bool:
        return self.supervisor.loaded()


class Backends:
    def __init__(
        self,
        cfg: Config,
        registry: Registry,
        speed: SpeedStats,
        engine: Engine,
        progress: Progress,
        prefix: Prefix,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], datetime.time] = lambda: datetime.datetime.now().time(),
        kept: Kept | None = None,
    ) -> None:
        self._cfg = cfg
        self._kept = kept or Kept(cfg.state)
        self._registry = registry
        self._speed = speed
        self._engine = engine
        self._progress = progress
        self._prefix = prefix
        self._transport = transport
        self._clock = clock
        self._by_name: dict[str, Backend] = {}
        # Loading one model may first unload another: one decision at a time.
        self._loading = asyncio.Lock()

    def _ready(self, name: str) -> ModelEntry:
        entry = self._registry.get(name)
        if not entry.ready:
            raise RegistryError(f"model {name!r} is not downloaded")
        return entry

    def get(self, name: str) -> Backend:
        """The model's backend, made on first use; RegistryError for a name the registry lacks."""
        if name in self._by_name:
            return self._by_name[name]
        self._registry.get(name)  # unknown: RegistryError
        cfg = self._cfg
        # Ports from [server] port up, one per model for the proxy's life.
        port = cfg.server_port + len(self._by_name)
        server = self._server(name)
        client = LlamaClient(f"http://127.0.0.1:{port}", cfg.state / "logs", self._transport)
        slots = SlotQueue(server.slots)
        folder = slots_dir(cfg, name)
        folder.mkdir(parents=True, exist_ok=True)  # llama-server will not create it
        store = SlotStore(folder, int(cfg.slot_cache_gb * 2**30))
        supervisor = Supervisor(
            command=lambda model: self._engine.launch(cfg, self._ready(model), port),
            healthy=lambda: client.healthy(self._engine.health_path),
            idle_s=server.idle_unload_s,
            log_path=cfg.state / "logs" / f"serve-{name}.out",
            on_stop=slots.forget,
        )

        def record(streams: int, timing: Timing) -> None:
            params = server_params(server, self._registry.get(name))
            self._speed.record(name, params, streams, timing)

        live = Live(server.slots, self._progress, server_log(cfg, name))
        turns = Turns(client, slots, store, record, self._prefix, lambda: self.held(name), live)
        backend = Backend(name, port, server, client, supervisor, slots, store, live, turns)
        self._by_name[name] = backend
        return backend

    def _server(self, name: str) -> Server:
        """The config's values, with keep_loaded as last set through the API."""
        server = self._cfg.server(name)
        return replace(server, keep_loaded=self._kept.get(Kind.MODEL, name, server.keep_loaded))

    def kept(self) -> list[str]:
        """Models to hold loaded: the config's, as changed through the API."""
        names = dict.fromkeys([*self._cfg.models, *self._kept.names(Kind.MODEL)])
        return [n for n in names if self._server(n).keep_loaded]

    async def keep(self, name: str, keep: bool) -> Backend:
        """Holds the model loaded from now on, loading it now, or lets it go when idle; the
        choice outlives a restart. RegistryError for a model not registered."""
        backend = self.get(name)
        self._kept.set(Kind.MODEL, name, keep)
        backend.server = replace(backend.server, keep_loaded=keep)
        if keep and not backend.loaded():
            await self.load(name)
        return backend

    def all(self) -> list[Backend]:
        return list(self._by_name.values())

    def loaded(self) -> list[Backend]:
        return [b for b in self._by_name.values() if b.loaded()]

    def is_loaded(self, name: str) -> bool:
        return name in self._by_name and self._by_name[name].loaded()

    async def _make_room(self, backend: Backend) -> None:
        """A model not kept loaded replaces any other such model, never a kept one."""
        if backend.server.keep_loaded:
            return
        for other in self.loaded():
            if other is backend or other.server.keep_loaded:
                continue
            if other.supervisor.inflight:
                raise BusyError(f"{other.name} has {other.supervisor.inflight} requests in flight")
            log.info("unloading %s for %s", other.name, backend.name)
            await other.supervisor.unload()

    async def begin(self, name: str) -> Backend:
        """Claim the model's server for one request, loading it if needed."""
        backend = self.get(name)
        if not backend.loaded():
            async with self._loading:
                await self._make_room(backend)
                await backend.supervisor.begin(name)
            return backend
        await backend.supervisor.begin(name)
        return backend

    async def end(self, name: str) -> None:
        await self.get(name).supervisor.end()

    @asynccontextmanager
    async def held(self, name: str) -> AsyncIterator[None]:
        """Background work counts as a request: the server stays loaded until it ends."""
        await self.begin(name)
        try:
            yield
        finally:
            await self.end(name)

    async def load(self, name: str) -> Backend:
        backend = self.get(name)
        async with self._loading:
            await self._make_room(backend)
            await backend.supervisor.load(name)
        return backend

    async def unload(self, name: str | None = None, force: bool = False) -> None:
        """One model, or every loaded one."""
        for backend in [self.get(name)] if name else self.loaded():
            await backend.supervisor.unload(force=force)

    async def tend(self) -> None:
        """Unload what idled past its limit where it may, and load a kept model found down."""
        now = self._clock()
        for name in self.kept():
            if self._registry.has(name):
                self.get(name)
        for backend in self.all():
            allowed = backend.server.may_unload(now)
            await backend.supervisor.reap_once(allowed)
            if backend.server.keep_loaded and not allowed and not backend.loaded():
                try:
                    await self.load(backend.name)
                except (BusyError, LoadError, RegistryError) as e:
                    log.warning("kept model %s not loaded: %s", backend.name, e)

    async def run(self, every_s: float) -> None:
        while True:
            await self.tend()
            await asyncio.sleep(every_s)

    async def aclose(self) -> None:
        for backend in self.all():
            await backend.client.aclose()
