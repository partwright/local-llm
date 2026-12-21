"""Load on demand, idle unload, no unload under a request; a sleeping process plays llama-server."""

import asyncio
import sys
from pathlib import Path

import pytest

from local_llm.engine import Launch
from local_llm.supervisor import BusyError, LoadError, Supervisor

SLEEPER = [sys.executable, "-c", "import time; time.sleep(3600)"]


def make(
    tmp_path: Path, idle_s: float, command: list[str] = SLEEPER
) -> tuple[Supervisor, list[int]]:
    stops: list[int] = []

    async def healthy() -> bool:
        return True

    sup = Supervisor(
        command=lambda model: Launch(command),
        healthy=healthy,
        idle_s=idle_s,
        log_path=tmp_path / "serve.out",
        on_stop=lambda: stops.append(1),
    )
    return sup, stops


def test_first_request_loads(tmp_path: Path) -> None:
    async def run() -> None:
        sup, _ = make(tmp_path, idle_s=60)
        assert not sup.loaded()
        await sup.begin("q4")
        assert sup.loaded() and sup.model == "q4"
        await sup.end()
        await sup.unload()

    asyncio.run(run())


def test_idle_unloads_and_calls_on_stop(tmp_path: Path) -> None:
    async def run() -> None:
        sup, stops = make(tmp_path, idle_s=0.2)
        await sup.begin("q4")
        await sup.end()
        await asyncio.sleep(0.3)
        await sup.reap_once()
        assert not sup.loaded() and stops == [1]

    asyncio.run(run())


def test_idle_waits_for_a_time_it_may_unload(tmp_path: Path) -> None:
    async def run() -> None:
        sup, stops = make(tmp_path, idle_s=0.2)
        await sup.begin("q4")
        await sup.end()
        await asyncio.sleep(0.3)
        await sup.reap_once(allowed=False)
        assert sup.loaded() and stops == []
        await sup.reap_once(allowed=True)
        assert not sup.loaded()

    asyncio.run(run())


def test_never_unloads_under_a_request(tmp_path: Path) -> None:
    async def run() -> None:
        sup, _ = make(tmp_path, idle_s=0.2)
        await sup.begin("q4")
        await asyncio.sleep(0.3)
        await sup.reap_once()
        assert sup.loaded()
        with pytest.raises(BusyError):
            await sup.unload()
        await sup.end()
        await sup.unload()

    asyncio.run(run())


def test_zero_idle_keeps_loaded(tmp_path: Path) -> None:
    async def run() -> None:
        sup, _ = make(tmp_path, idle_s=0)
        await sup.begin("q4")
        await sup.end()
        await sup.reap_once()
        assert sup.loaded()
        assert sup.status()["unload_in_s"] is None
        await sup.unload()

    asyncio.run(run())


def test_a_crashing_server_is_a_load_error(tmp_path: Path) -> None:
    async def run() -> None:
        stops: list[int] = []

        async def never() -> bool:
            return False

        sup = Supervisor(
            command=lambda model: Launch([sys.executable, "-c", "raise SystemExit(3)"]),
            healthy=never,
            idle_s=60,
            log_path=tmp_path / "serve.out",
            on_stop=lambda: stops.append(1),
        )
        with pytest.raises(LoadError, match="exited 3"):
            await sup.begin("q4")
        assert sup.inflight == 0 and not sup.loaded()

    asyncio.run(run())
