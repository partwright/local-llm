"""Which compute slot a turn runs on, and the conversation states saved between turns."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)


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


class SlotStore:
    """Slot files under llama-server's --slot-save-path, LRU by mtime under a byte cap; an
    evicted conversation only pays a cold prefill."""

    def __init__(self, directory: Path, cap_bytes: int) -> None:
        self.dir = directory
        self.cap = cap_bytes
        self._lock = threading.Lock()

    def has(self, name: str) -> bool:
        return (self.dir / name).exists()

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
                log.info("evicted %s", victim.name)
