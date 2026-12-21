"""Which compute slot a turn runs on, and the conversation states saved between turns."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from .prefix import Chain

log = logging.getLogger(__name__)
PREFIX_SUFFIX = ".prefix"  # beside a slot file: the prefix chain it starts with


class SlotQueue:
    """Free slots with affinity: a conversation returns to the slot that last served it, whose
    state is then current and needs no restore."""

    def __init__(self, n: int) -> None:
        self._n = n
        self._free = list(range(n))
        self._latest: dict[str, int] = {}  # conversation -> the slot holding its newest state
        self._cond = asyncio.Condition()

    async def acquire(self, key: str | None) -> tuple[int, bool]:
        """The slot and whether it already holds the conversation's newest state."""
        async with self._cond:
            await self._cond.wait_for(lambda: bool(self._free))
            wanted = self._latest.get(key) if key else None
            if wanted in self._free:
                self._free.remove(wanted)
                return wanted, True
            slot = self._free.pop(0)
            self._latest = {k: s for k, s in self._latest.items() if s != slot}
            if key:
                self._latest[key] = slot
            return slot, False

    async def release(self, slot: int) -> None:
        async with self._cond:
            self._free.append(slot)
            self._cond.notify()

    @property
    def busy(self) -> int:
        return self._n - len(self._free)

    def forget(self) -> None:
        """A stopped server holds no state: every next turn restores from its file."""
        self._latest.clear()


@dataclass(frozen=True)
class Match:
    start: str | None  # a saved state whose whole prefix the request repeats; longest, smallest
    start_entries: int
    diverges_at: int  # most chain entries shared with a state the request parts from


class SlotStore:
    """Slot files under llama-server's --slot-save-path, LRU by mtime under a byte cap; an
    evicted conversation only pays a cold prefill."""

    def __init__(self, directory: Path, cap_bytes: int) -> None:
        self.dir = directory
        self.cap = cap_bytes
        self._lock = threading.Lock()

    def has(self, name: str) -> bool:
        return (self.dir / name).exists()

    def _prefix(self, name: str) -> Path:
        return self.dir / f"{name}{PREFIX_SUFFIX}"

    def remember(self, name: str, chain: list[str], tokens: int) -> None:
        """The prefix a saved state starts with, so a new conversation can start from it."""
        self._prefix(name).write_text(json.dumps({"chain": chain, "tokens": tokens}))

    def saved_chain(self, name: str) -> list[str] | None:
        """The chain a saved state starts with; None when the state or its chain is gone."""
        if not self.has(name):
            return None
        try:
            return json.loads(self._prefix(name).read_text())["chain"]
        except (OSError, ValueError, KeyError) as e:
            log.warning("no prefix chain for %s: %s", name, e)
            return None

    def match(self, chain: Chain, min_chars: int) -> Match:
        """Where a new conversation can start, and whether another one parted from it, counting
        only what shares at least `min_chars` of leading text."""
        start: tuple[int, int, str] | None = None  # chunks, -tokens, name
        diverges_at = 0
        for p in self.dir.glob(f"*{PREFIX_SUFFIX}"):
            name = p.name.removesuffix(PREFIX_SUFFIX)
            try:
                saved = json.loads(p.read_text())
            except (OSError, ValueError) as e:
                log.warning("unreadable prefix %s: %s", p.name, e)
                continue
            if not self.has(name):
                continue
            theirs: list[str] = saved["chain"]
            shared = 0
            for a, b in zip(chain.entries, theirs, strict=False):
                if a != b:
                    break
                shared += 1
            if not shared or chain.ends[shared - 1] < min_chars:
                continue
            if shared == len(theirs):  # its state ends inside this prompt, at a checkpoint
                candidate = (shared, -saved["tokens"], name)
                start = max(start, candidate) if start else candidate
            else:
                diverges_at = max(diverges_at, shared)
        if start is None:
            return Match(None, 0, diverges_at)
        return Match(start[2], start[0], diverges_at)

    def touch(self, name: str) -> None:
        os.utime(self.dir / name)

    def evict(self) -> None:
        with self._lock:
            files = sorted(self.dir.glob("*.bin"), key=lambda p: p.stat().st_mtime)
            total = sum(p.stat().st_size for p in files)
            while total > self.cap and files:
                victim = files.pop(0)
                total -= victim.stat().st_size
                victim.unlink()
                self._prefix(victim.name).unlink(missing_ok=True)
                log.info("evicted %s", victim.name)
