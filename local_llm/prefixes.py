"""The `prefix` seam: how a new conversation's slot gets the text it shares with earlier ones.
`chain` keeps a lead per client plus a snapshot wherever conversations part; `last-special`
keeps one lead per model, as coderote's PrefixCache does (docs/design-prefix.md)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .prefix import Chain, Lead, exact_prefix
from .slots import Match, SlotStore
from .upstream import LlamaClient

log = logging.getLogger(__name__)
SNAPSHOT_PREFIX = "prefix-"
LEAD_FILE = "lead.bin"  # last-special's one file in a model's slot folder


class Host(Protocol):
    """What a model's turns lend a strategy: its server, its slot files, its slots."""

    @property
    def client(self) -> LlamaClient: ...

    @property
    def store(self) -> SlotStore: ...

    async def prefill(self, slot: int, text: str, name: str, entries: list[str]) -> int | None:
        """`text` read alone into a clean slot and saved as `name`; the tokens saved."""
        ...

    def hold(self) -> AbstractAsyncContextManager[None]:
        """Keeps the server loaded meanwhile."""
        ...

    def spare_slot(self, name: str) -> AbstractAsyncContextManager[int]:
        """A slot for background work on `name`, shown as a prefix in the live view."""
        ...


@dataclass(frozen=True)
class Opening:
    """A turn of a conversation with no saved state of its own, on a clean slot."""

    lead: Lead | None
    chain: Chain | None
    continuing: bool  # has an earlier reply: its state was evicted, or the server restarted


@dataclass(frozen=True)
class Opened:
    restored: int | None  # tokens put in the slot; None leaves it to be erased
    then: Callable[[], None] | None = None  # after the turn is saved: background work


class Prefix(Protocol):
    async def open(self, host: Host, slot: int, opening: Opening) -> Opened: ...


async def _restore(host: Host, slot: int, name: str) -> int | None:
    restored = (await host.client.slot_action(slot, "restore", name)).get("n_restored")
    if not isinstance(restored, int):
        return None
    host.store.touch(name)
    return restored


class Chained:
    """Each saved state's leading text as a chain of hashes; a new conversation restores the
    longest one it repeats whole. A first conversation with a lead of its own saves the lead;
    when a later one parts from a saved one further in, what they share is saved in the
    background. Only leads of at least `min_chars` are saved."""

    def __init__(self, min_chars: int) -> None:
        if min_chars < 0:
            raise ValueError(f"[prefix] use = 'chain': min_chars {min_chars} is negative")
        self.min_chars = min_chars
        self._snapshots: dict[Path, asyncio.Task[None]] = {}

    async def open(self, host: Host, slot: int, opening: Opening) -> Opened:
        lead, chain = opening.lead, opening.chain
        if lead is None or chain is None:
            return Opened(None)
        match = host.store.match(chain, self.min_chars)
        restored = None
        if match.start:
            # the server keeps the restored tokens this prompt repeats and reads the rest
            restored = await _restore(host, slot, match.start)
            log.info(
                "starts from %s: %d chars shared, %s tokens restored",
                match.start.removesuffix(".bin"),
                chain.ends[match.start_entries - 1],
                restored,
            )
        elif match.diverges_at == 0 and self._worth_saving(chain):
            restored = await self._save_lead(host, slot, lead, chain)
        return Opened(restored, lambda: self._maybe_snapshot(host, lead, chain, match))

    def _worth_saving(self, chain: Chain) -> bool:
        return chain.lead > 0 and chain.ends[chain.lead - 1] >= self.min_chars

    async def _save_lead(self, host: Host, slot: int, lead: Lead, chain: Chain) -> int | None:
        """The lead read alone and saved; the turn then goes on from it."""
        name = f"{SNAPSHOT_PREFIX}{chain.entries[chain.lead - 1]}.bin"
        try:
            text = await exact_prefix(host.client, lead, None)
            if text is None:
                log.info("no lead prefix: no template boundary found")
                return None
            return await host.prefill(slot, text, name, chain.entries[: chain.lead])
        except Exception:
            log.exception("lead prefix %s failed", name)
            return None

    def _maybe_snapshot(self, host: Host, lead: Lead, chain: Chain, match: Match) -> None:
        """Another conversation parted from this one further in than any saved prefix reaches:
        save what they share, so the next new conversation skips it."""
        n = match.diverges_at
        if n <= match.start_entries:
            return
        name = f"{SNAPSHOT_PREFIX}{chain.entries[n - 1]}.bin"
        where = host.store.dir / name
        if where in self._snapshots or host.store.has(name):
            return
        task = asyncio.create_task(
            self._snapshot(host, lead, chain.ends[n - 1], name, chain.entries[:n])
        )
        self._snapshots[where] = task
        task.add_done_callback(lambda _: self._snapshots.pop(where, None))

    async def _snapshot(
        self, host: Host, lead: Lead, chars: int, name: str, entries: list[str]
    ) -> None:
        try:
            async with host.hold():
                text = await exact_prefix(host.client, lead, chars)
                if text is None:
                    log.info(
                        "no prefix snapshot: conversations part at char %d, no boundary", chars
                    )
                    return
                async with host.spare_slot(name) as slot:
                    await host.prefill(slot, text, name, entries)
        except Exception:
            log.exception("prefix snapshot %s failed", name)


@dataclass
class LastSpecial:
    """coderote's PrefixCache: one saved lead per model, replaced by the next new conversation
    with another lead, so a model keeps one file and no work runs in the background. A
    continuing conversation never replaces it."""

    _building: dict[Path, asyncio.Lock] = field(default_factory=dict, init=False)

    async def open(self, host: Host, slot: int, opening: Opening) -> Opened:
        lead, chain = opening.lead, opening.chain
        if lead is None or chain is None or chain.lead == 0:
            return Opened(None)
        entries = chain.entries[: chain.lead]
        lock = self._building.setdefault(host.store.dir, asyncio.Lock())
        async with lock:  # two slots must not write the one file at once
            if host.store.saved_chain(LEAD_FILE) == entries:
                restored = await _restore(host, slot, LEAD_FILE)
                if restored is not None:
                    log.info("starts from the saved lead: %d tokens restored", restored)
                    return Opened(restored)
            if opening.continuing:
                return Opened(None)
            try:
                text = await exact_prefix(host.client, lead, None)
                if text is None:
                    log.info("no lead prefix: no template boundary found")
                    return Opened(None)
                return Opened(await host.prefill(slot, text, LEAD_FILE, entries))
            except Exception:
                log.exception("lead prefix failed")
                return Opened(None)
