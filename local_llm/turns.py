"""One generation turn pinned to a slot: restore the conversation's saved state unless the slot
still holds it, stream the reply, then save the state back and report how fast it ran. A new
conversation starts from a saved prefix it repeats; the first one with a lead of its own saves
that lead before its turn, and once two conversations part, a snapshot of what they share is made
in the background for the next one. Each prefix ends at an exact template boundary."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager

from .conversation import (
    Json,
    conversation_key,
    key_trace,
    map_effort,
    normalize_responses_input,
)
from .live import COUNT_PATHS, Live, State, Work
from .meter import Meter, Timing
from .prefix import Chain, Lead, chain_of, exact_prefix, lead_of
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
        live: Live,
    ) -> None:
        self._live = live
        self._min_chars = prefix_min_chars
        self._client = client
        self._slots = slots
        self._store = store
        self._on_timing = on_timing
        self._hold = hold
        self._ids = itertools.count()
        self._peaks: dict[int, int] = {}  # running turn -> most streams seen at once
        self._snapshots: dict[str, asyncio.Task[None]] = {}  # name -> snapshot being made
        self._saving: set[asyncio.Task[None]] = set()  # turns whose state is being saved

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
        match = self._store.match(chain, self._min_chars) if new and chain else None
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
                        (key or "-")[:8],
                        match.start.removesuffix(".bin"),
                        chain.ends[match.start_entries - 1] if chain else 0,
                        restored,
                    )
                elif lead and chain and match and self._leads_alone(chain, match):
                    restored = await self._save_lead(slot, lead, chain)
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
                    self._after(slot, key, chain, turn, meter, waited, restored, match, lead)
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
        match: Match | None,
        lead: Lead | None,
    ) -> None:
        async with self._hold():  # the server stays loaded until the state is on disk
            await self._finish(slot, key, chain, turn, meter, waited, restored)
        if match and lead and chain:
            self._maybe_snapshot(lead, chain, match)

    def _leads_alone(self, chain: Chain, match: Match) -> bool:
        """Nothing saved shares this request's lead, and the lead is worth a file of its own."""
        return (
            match.diverges_at == 0
            and chain.lead > 0
            and chain.ends[chain.lead - 1] >= self._min_chars
        )

    async def _prefill(self, slot: int, text: str, name: str, entries: list[str]) -> int | None:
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

    async def _save_lead(self, slot: int, lead: Lead, chain: Chain) -> int | None:
        """A first conversation: its lead read alone and saved, then its turn goes on from it."""
        name = f"{SNAPSHOT_PREFIX}{chain.entries[chain.lead - 1]}.bin"
        try:
            text = await exact_prefix(self._client, lead, None)
            if text is None:
                log.info("no lead prefix: no template boundary found")
                return None
            return await self._prefill(slot, text, name, chain.entries[: chain.lead])
        except Exception:
            log.exception("lead prefix %s failed", name)
            return None

    def _maybe_snapshot(self, lead: Lead, chain: Chain, match: Match) -> None:
        """Another conversation parted from this one further in than any saved prefix reaches:
        save what they share, so the next new conversation skips it."""
        n = match.diverges_at
        if n <= match.start_entries:
            return
        name = f"{SNAPSHOT_PREFIX}{chain.entries[n - 1]}.bin"
        if name in self._snapshots or self._store.has(name):
            return
        task = asyncio.create_task(self._snapshot(lead, chain.ends[n - 1], name, chain.entries[:n]))
        self._snapshots[name] = task
        task.add_done_callback(lambda _: self._snapshots.pop(name, None))

    async def _snapshot(self, lead: Lead, chars: int, name: str, entries: list[str]) -> None:
        try:
            async with self._hold():
                text = await exact_prefix(self._client, lead, chars)
                if text is None:
                    log.info(
                        "no prefix snapshot: conversations part at char %d, no boundary", chars
                    )
                    return
                ticket = self._live.waiting(Work.PREFIX, name)
                try:
                    slot, _ = await self._slots.acquire(None)
                finally:
                    self._live.placed(ticket)
                try:
                    await self._prefill(slot, text, name, entries)
                finally:
                    self._live.done(slot)
                    await self._slots.release(slot)
        except Exception:
            log.exception("prefix snapshot %s failed", name)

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
