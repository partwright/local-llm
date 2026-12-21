"""A turn's reply ends before its state is saved: the client never waits for the save, and the
slot's next turn does."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from local_llm.live import Live
from local_llm.prefixes import Chained
from local_llm.progress import Slots
from local_llm.slots import SlotQueue, SlotStore
from local_llm.turns import Turns
from local_llm.upstream import Reply


class SlowSave:
    """llama-server whose save waits until the test lets it go."""

    def __init__(self) -> None:
        self.go = asyncio.Event()
        self.saved: list[str] = []

    async def slot_action(self, slot: int, action: str, name: str | None = None) -> dict[str, Any]:
        if action == "save":
            await self.go.wait()
            self.saved.append(name or "")
            return {"n_saved": 10}
        return {}

    async def forward(self, *_: Any) -> Reply:
        async def chunks() -> AsyncIterator[bytes]:
            yield b'{"choices": []}'

        return Reply(200, {}, chunks())


def test_the_reply_ends_before_the_save_and_the_next_turn_waits(tmp_path: Path) -> None:
    async def run() -> None:
        client = SlowSave()
        turns = Turns(
            client,  # type: ignore[arg-type]
            SlotQueue(1),
            SlotStore(tmp_path, 2**30),
            lambda streams, timing: None,
            Chained(10**9),
            contextlib.nullcontext,  # type: ignore[arg-type]
            Live(1, Slots(), tmp_path / "server.log"),
        )
        body = {"messages": [{"role": "user", "content": "hi"}], "user": "conversation"}

        async def drain() -> None:
            reply = await turns.run("/v1/chat/completions", "", {}, dict(body), {})
            async for _ in reply.chunks:
                pass

        await asyncio.wait_for(drain(), 1)  # ends with the save still waiting
        assert client.saved == []
        second = asyncio.create_task(drain())
        await asyncio.sleep(0.1)
        assert not second.done()  # the one slot is still saving
        client.go.set()
        await asyncio.wait_for(second, 1)
        assert len(client.saved) == 2

    asyncio.run(run())
