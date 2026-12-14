"""One generation turn pinned to a slot: restore the conversation's saved state unless the slot
still holds it, stream the reply, then save the state back and report how fast it ran. A new
conversation starts from a saved prefix it repeats; once two conversations part, a snapshot of
what they share is made in the background for the next one."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager

from .conversation import (
    PREFIX_CHUNK,
    Json,
    conversation_key,
    cut_prefix,
    key_trace,
    map_effort,
    normalize_responses_input,
    prefix_chain,
)
from .meter import Meter, Timing
from .slots import Match, SlotQueue, SlotStore
from .upstream import LlamaClient, Reply

log = logging.getLogger(__name__)
OnTiming = Callable[[int, Timing], None]  # peak concurrent streams, timing
Hold = Callable[[], AbstractAsyncContextManager[None]]  # keeps the server loaded meanwhile
SNAPSHOT_PREFIX = "prefix-"


class Turns:
    def __init__(
        self,
        client: LlamaClient,
        slots: SlotQueue,
        store: SlotStore,
        on_timing: OnTiming,
        prefix_min_chars: int,
        hold: Hold,
    ) -> None:
        self._min_chunks = max(1, prefix_min_chars // PREFIX_CHUNK)
        self._client = client
        self._slots = slots
        self._store = store
        self._on_timing = on_timing
        self._hold = hold
        self._ids = itertools.count()
        self._peaks: dict[int, int] = {}  # running turn -> most streams seen at once
        self._snapshots: dict[str, asyncio.Task[None]] = {}  # name -> snapshot being made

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
        chain = prefix_chain(body)
        log.info("key %s parts %s", (key or "-")[:8], key_trace(body))
        new = bool(key) and not self._store.has(key or "")
        match = self._store.match(chain, self._min_chunks) if new else None
        t0 = time.monotonic()
        slot, current = await self._slots.acquire(key)
        waited = time.monotonic() - t0
        turn = self._started()
        try:
            restored = None
            if not current:
                if key and not new:
                    reply = await self._client.slot_action(slot, "restore", key)
                    restored = reply.get("n_restored")
                    self._store.touch(key)
                elif key and match and match.start:
                    # the server keeps the restored tokens this prompt repeats and reads the rest
                    reply = await self._client.slot_action(slot, "restore", match.start)
                    restored = reply.get("n_restored")
                    self._store.touch(match.start)
                    log.info(
                        "key %s starts from %s: %d chars shared, %s tokens restored",
                        key[:8],
                        match.start.removesuffix(".bin"),
                        match.start_chunks * PREFIX_CHUNK,
                        restored,
                    )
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
                await asyncio.shield(self._finish(slot, key, chain, turn, meter, waited, restored))
                if match:
                    self._maybe_snapshot(path, body, chain, match)

        return Reply(upstream.status, upstream.headers, chunks())

    def _maybe_snapshot(self, path: str, body: Json, chain: list[str], match: Match) -> None:
        """Another conversation parted from this one further in than any saved prefix reaches:
        save what they share, so the next new conversation skips it."""
        n = match.diverges_at
        if n <= match.start_chunks:
            return
        name = f"{SNAPSHOT_PREFIX}{chain[n - 1]}.bin"
        if name in self._snapshots or self._store.has(name):
            return
        probe = cut_prefix(body, n * PREFIX_CHUNK)
        if probe is None:
            log.info("no prefix snapshot: conversations part inside the tools, at chunk %d", n)
            return
        task = asyncio.create_task(self._snapshot(path, probe, name, chain[:n]))
        self._snapshots[name] = task
        task.add_done_callback(lambda _: self._snapshots.pop(name, None))

    async def _snapshot(self, path: str, probe: Json, name: str, chain: list[str]) -> None:
        try:
            async with self._hold():
                slot, _ = await self._slots.acquire(None)
                try:
                    t0 = time.monotonic()
                    await self._client.slot_action(slot, "erase")
                    probe["id_slot"] = slot
                    reply = await self._client.forward(
                        "POST", path, "", {"content-type": "application/json"},
                        json.dumps(probe).encode(),
                    )  # fmt: skip
                    async for _ in reply.chunks:
                        pass
                    if reply.status != 200:
                        log.warning("prefix snapshot %s: server answered %d", name, reply.status)
                        return
                    saved = (await self._client.slot_action(slot, "save", name)).get("n_saved")
                    if isinstance(saved, int):
                        self._store.remember(name, chain, saved)
                    log.info(
                        "prefix snapshot %s: %d chars, %s tokens in %.0f s",
                        name.removesuffix(".bin"),
                        len(chain) * PREFIX_CHUNK,
                        saved,
                        time.monotonic() - t0,
                    )
                finally:
                    await self._slots.release(slot)
        except Exception:
            log.exception("prefix snapshot %s failed", name)

    async def _finish(
        self,
        slot: int,
        key: str | None,
        chain: list[str],
        turn: int,
        meter: Meter,
        waited: float,
        restored: object,
    ) -> None:
        streams = self._peaks.pop(turn, 1)
        try:
            saved = None
            if key:
                saved = (await self._client.slot_action(slot, "save", key)).get("n_saved")
                if isinstance(saved, int):
                    self._store.remember(key, chain, saved)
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
            await self._slots.release(slot)
            self._store.evict()
