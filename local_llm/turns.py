"""One generation turn pinned to a slot: restore the conversation's saved state unless the slot
still holds it, stream the reply, then save the state back and report how fast it ran."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping

from .conversation import Json, conversation_key, normalize_responses_input
from .meter import Meter, Timing
from .slots import SlotQueue, SlotStore
from .upstream import LlamaClient, Reply

log = logging.getLogger(__name__)
OnTiming = Callable[[str, int, Timing], None]  # endpoint, peak concurrent streams, timing


class Turns:
    def __init__(
        self, client: LlamaClient, slots: SlotQueue, store: SlotStore, on_timing: OnTiming
    ) -> None:
        self._client = client
        self._slots = slots
        self._store = store
        self._on_timing = on_timing
        self._ids = itertools.count()
        self._peaks: dict[int, int] = {}  # running turn -> most streams seen at once

    def _started(self) -> int:
        busy = self._slots.busy
        for turn in self._peaks:
            self._peaks[turn] = max(self._peaks[turn], busy)
        turn = next(self._ids)
        self._peaks[turn] = busy
        return turn

    async def run(self, path: str, query: str, headers: Mapping[str, str], body: Json) -> Reply:
        normalize_responses_input(body)
        key = conversation_key(body)
        t0 = time.monotonic()
        slot, current = await self._slots.acquire(key)
        waited = time.monotonic() - t0
        turn = self._started()
        try:
            restored = None
            if not current:
                if key and self._store.has(key):
                    reply = await self._client.slot_action(slot, "restore", key)
                    restored = reply.get("n_restored")
                    self._store.touch(key)
                if restored is None:  # no file, or one the server refused: start clean
                    await self._client.slot_action(slot, "erase")
            body["id_slot"] = slot
            sent = time.monotonic()
            meter = Meter(sent)
            upstream = await self._client.forward(
                "POST", path, query, headers, json.dumps(body).encode()
            )
        except BaseException:
            self._peaks.pop(turn, None)
            await self._slots.release(slot)
            raise

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.chunks:
                    meter.feed(chunk)
                    yield chunk
            finally:
                # shielded: a client hanging up must not leak the slot or skip the save
                await asyncio.shield(self._finish(slot, key, turn, path, meter, waited, restored))

        return Reply(upstream.status, upstream.headers, chunks())

    async def _finish(
        self,
        slot: int,
        key: str | None,
        turn: int,
        path: str,
        meter: Meter,
        waited: float,
        restored: object,
    ) -> None:
        streams = self._peaks.pop(turn, 1)
        try:
            saved = None
            if key:
                saved = (await self._client.slot_action(slot, "save", key)).get("n_saved")
            timing = meter.result()
            if timing is not None:
                self._on_timing(path, streams, timing)
            log.info(
                "slot %d key %s wait %.1fs restored %s saved %s streams %d %s",
                slot,
                (key or "-")[:8],
                waited,
                restored,
                saved,
                streams,
                f"prefill {timing.prompt_n} in {timing.prompt_ms:.0f} ms, "
                f"decode {timing.predicted_n} in {timing.predicted_ms:.0f} ms ({timing.source})"
                if timing
                else "no timing",
            )
        finally:
            await self._slots.release(slot)
            self._store.evict()
