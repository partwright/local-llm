"""One generation turn pinned to a slot: restore the conversation's saved state unless the slot
still holds it, stream the reply, then save the state back and report how fast it ran. A conversation with no saved state of its
own starts as the `prefix` seam puts it (prefixes.py)."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from .conversation import (
    Json,
    continues,
    conversation_key,
    key_trace,
    map_effort,
    normalize_responses_input,
)
from .live import COUNT_PATHS, Live, State, Work
from .meter import Meter, Timing
from .prefix import Chain, chain_of, lead_of
from .prefixes import Opened, Opening, Prefix
from .slots import SlotQueue, SlotStore
from .upstream import LlamaClient, Reply

log = logging.getLogger(__name__)
OnTiming = Callable[[int, Timing], None]  # peak concurrent streams, timing
Hold = Callable[[], AbstractAsyncContextManager[None]]  # keeps the server loaded meanwhile


class Turns:
    def __init__(
        self,
        client: LlamaClient,
        slots: SlotQueue,
        store: SlotStore,
        on_timing: OnTiming,
        prefix: Prefix,
        hold: Hold,
        live: Live,
    ) -> None:
        self._live = live
        self._prefix = prefix
        self._client = client
        self._slots = slots
        self._store = store
        self._on_timing = on_timing
        self._hold = hold
        self._ids = itertools.count()
        self._peaks: dict[int, int] = {}  # running turn -> most streams seen at once
        self._saving: set[asyncio.Task[None]] = set()  # turns whose state is being saved

    @property
    def client(self) -> LlamaClient:
        return self._client

    @property
    def store(self) -> SlotStore:
        return self._store

    def hold(self) -> AbstractAsyncContextManager[None]:
        return self._hold()

    @asynccontextmanager
    async def spare_slot(self, name: str) -> AsyncIterator[int]:
        ticket = self._live.waiting(Work.PREFIX, name)
        try:
            slot, _ = await self._slots.acquire(None)
        finally:
            self._live.placed(ticket)
        try:
            yield slot
        finally:
            self._live.done(slot)
            await self._slots.release(slot)

    def _started(self) -> int:
        busy = self._slots.busy
        for turn in self._peaks:
            self._peaks[turn] = max(self._peaks[turn], busy)
        turn = next(self._ids)
        self._peaks[turn] = busy
        return turn

    async def run(
        self,
        path: str,
        query: str,
        headers: Mapping[str, str],
        body: Json,
        effort: Mapping[str, str],
    ) -> Reply:
        normalize_responses_input(body)
        renamed = map_effort(body, dict(effort))
        if renamed:
            log.info("effort %s sent as %s", *renamed)
        key = conversation_key(body)
        lead = lead_of(path, body)
        chain = chain_of(lead) if lead else None
        log.info("key %s parts %s", (key or "-")[:8], key_trace(body))
        new = bool(key) and not self._store.has(key or "")
        t0 = time.monotonic()
        ticket = self._live.waiting(Work.TURN, key)
        try:
            slot, current = await self._slots.acquire(key)
        finally:
            self._live.placed(ticket)
        waited = time.monotonic() - t0
        turn = self._started()
        try:
            self._live.start(slot, Work.TURN, key, State.QUEUED if current else State.RESTORING)
            restored = None
            opened: Opened | None = None
            if not current:
                if key and not new:
                    reply = await self._client.slot_action(slot, "restore", key)
                    restored = reply.get("n_restored")
                    self._store.touch(key)
                elif new:
                    opened = await self._prefix.open(
                        self, slot, Opening(lead, chain, continues(body))
                    )
                    restored = opened.restored
                if restored is None:  # no file, or one the server refused: start clean
                    await self._client.slot_action(slot, "erase")
            body["id_slot"] = slot
            sent = time.monotonic()
            meter = Meter(sent)
            activity = self._live.start(slot, Work.TURN, key, State.QUEUED)
            activity.meter = meter
            if path in COUNT_PATHS:
                activity.count = (COUNT_PATHS[path], body)
            upstream = await self._client.forward(
                "POST", path, query, headers, json.dumps(body).encode()
            )
        except BaseException:
            self._peaks.pop(turn, None)
            self._live.done(slot)
            await self._slots.release(slot)
            raise

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.chunks:
                    meter.feed(chunk)
                    yield chunk
            finally:
                # After the reply, not before its end: the client never waits for the save, the
                # slot's next turn does, since the slot is released only once it is saved. A task:
                # a client hanging up must not leak the slot or skip the save.
                task = asyncio.create_task(
                    self._after(slot, key, chain, turn, meter, waited, restored, opened)
                )
                self._saving.add(task)
                task.add_done_callback(self._saving.discard)

        return Reply(upstream.status, upstream.headers, chunks())

    async def _after(
        self,
        slot: int,
        key: str | None,
        chain: Chain | None,
        turn: int,
        meter: Meter,
        waited: float,
        restored: object,
        opened: Opened | None,
    ) -> None:
        async with self._hold():  # the server stays loaded until the state is on disk
            await self._finish(slot, key, chain, turn, meter, waited, restored)
        if opened and opened.then:
            opened.then()

    async def prefill(self, slot: int, text: str, name: str, entries: list[str]) -> int | None:
        """Read `text` alone into a clean slot and save it as a prefix; the tokens saved."""
        t0 = time.monotonic()
        await self._client.slot_action(slot, "erase")
        activity = self._live.start(slot, Work.PREFIX, name, State.QUEUED)
        activity.count = ("/tokenize", {"content": text, "add_special": False})
        done = await self._client.post_json(
            "/completion",
            {"prompt": text, "n_predict": 0, "cache_prompt": True, "id_slot": slot},
        )
        if done is None:
            return None
        self._live.phase(slot, State.SAVING)
        saved = (await self._client.slot_action(slot, "save", name)).get("n_saved")
        if not isinstance(saved, int):
            return None
        self._store.remember(name, entries, saved)
        log.info(
            "prefix %s: %d chars, %d tokens read and saved in %.1f s",
            name.removesuffix(".bin"),
            len(text),
            saved,
            time.monotonic() - t0,
        )
        return saved

    async def _finish(
        self,
        slot: int,
        key: str | None,
        chain: Chain | None,
        turn: int,
        meter: Meter,
        waited: float,
        restored: object,
    ) -> None:
        streams = self._peaks.pop(turn, 1)
        try:
            saved = None
            if key:
                self._live.phase(slot, State.SAVING)
                saved = (await self._client.slot_action(slot, "save", key)).get("n_saved")
                if isinstance(saved, int):
                    self._store.remember(key, chain.entries if chain else [], saved)
            timing = meter.result()
            if timing is not None:
                self._on_timing(streams, timing)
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
            self._live.done(slot)
            await self._slots.release(slot)
            self._store.evict()
