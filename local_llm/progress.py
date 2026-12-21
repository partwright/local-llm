"""The `progress` seam: what llama-server is doing on each slot right now, for `live.py`. `slots`
polls its `/slots`; `log` follows its log file, as coderote's ServerLog.kt did."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reading:
    """One busy slot; a slot not in a reading is idle."""

    prompt_tokens: int  # in the slot so far, restored ones included
    decoded: int  # 0 while reading the prompt
    processed: int | None = None  # prompt tokens computed for this request, for a rate
    share: float | None = None  # of the prompt read, when the server says
    rate: float | None = None  # the server's own tokens per second in the current phase
    cancelled: bool = False  # the client left; the server notices at the next batch


class Upstream(Protocol):
    async def get_json(self, path: str) -> Any: ...


class Progress(Protocol):
    async def read(self, upstream: Upstream, log_file: Path) -> dict[int, Reading]:
        """Busy slots by id, from the running server or the log it writes."""
        ...


class Slots:
    """llama-server's `GET /slots`: answered between prompt batches."""

    async def read(self, upstream: Upstream, log_file: Path) -> dict[int, Reading]:
        raw = await upstream.get_json("/slots")
        if not isinstance(raw, list):
            return {}
        out = {}
        for s in raw:
            if not isinstance(s, dict) or "id" not in s or not s.get("is_processing"):
                continue
            out[int(s["id"])] = Reading(
                prompt_tokens=int(s.get("n_prompt_tokens", 0)),
                decoded=int((s.get("next_token") or [{}])[0].get("n_decoded", 0)),
                processed=int(s.get("n_prompt_tokens_processed", 0)),
            )
        return out


# llama-server's slot lines: "slot <func>: id  1 | task 7 | <message>" (SLT_INF in
# tools/server/server-common.h); a line without the prefix counts for slot 0.
SLOT = re.compile(r"\bid\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|")
PREFILL = re.compile(
    r"prompt processing, n_tokens =\s*(\d+), progress =\s*([\d.]+), "
    r"t =\s*[\d.]+ s /\s*([\d.]+) tokens per second"
)
GENERATE = re.compile(r"n_gen =\s*(\d+), tg =\s*([\d.]+) t/s")
CANCEL = re.compile(r"cancel task, id_task = (\d+)")  # names the task, not the slot
LAUNCH = "launch_slot_:"
RELEASE = "stop processing"
IDLE = Reading(0, 0)


@dataclass
class _Tail:
    offset: int = 0
    partial: str = ""
    slots: dict[int, Reading] = field(default_factory=dict)
    tasks: dict[int, int] = field(default_factory=dict)  # task id to the slot running it

    def take(self, line: str) -> None:
        if c := CANCEL.search(line):
            slot = self.tasks.get(int(c.group(1)))
            if slot in self.slots:
                self.slots[slot] = replace(self.slots[slot], cancelled=True)
            return
        m = SLOT.search(line)
        slot = int(m.group(1)) if m else 0
        if LAUNCH in line:
            self.slots[slot] = IDLE
            if m:
                self.tasks = {t: s for t, s in self.tasks.items() if s != slot}
                self.tasks[int(m.group(2))] = slot
        elif RELEASE in line:
            self.slots.pop(slot, None)
        elif p := PREFILL.search(line):
            self.slots[slot] = replace(
                self.slots.get(slot, IDLE),
                prompt_tokens=int(p.group(1)),
                decoded=0,
                share=float(p.group(2)),
                rate=float(p.group(3)),
            )
        elif g := GENERATE.search(line):
            self.slots[slot] = replace(
                self.slots.get(slot, IDLE), decoded=int(g.group(1)), rate=float(g.group(2))
            )


class Log:
    """Tails the server's log. Needs no HTTP while the server is busy, and sees a cancel, which
    `/slots` does not show."""

    def __init__(self) -> None:
        self._tails: dict[Path, _Tail] = {}

    async def read(self, upstream: Upstream, log_file: Path) -> dict[int, Reading]:
        tail = self._tails.setdefault(log_file, _Tail())
        try:
            size = log_file.stat().st_size
            if size < tail.offset:  # a new server truncated it
                tail = self._tails[log_file] = _Tail()
            with log_file.open("rb") as f:
                f.seek(tail.offset)
                data = f.read(size - tail.offset)
        except OSError as e:
            log.info("progress log %s unreadable: %s", log_file, e)
            return dict(tail.slots)
        tail.offset += len(data)
        lines = (tail.partial + data.decode("utf-8", errors="replace")).split("\n")
        tail.partial = lines.pop()
        for line in lines:
            tail.take(line)
        return dict(tail.slots)
