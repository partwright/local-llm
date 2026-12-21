"""What each slot is doing right now: the proxy's own phase of a turn (waiting for a slot,
restoring, saving) joined with llama-server's `/slots` while the request runs there."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, TypedDict

from .meter import Meter

# where llama-server counts a request's prompt tokens without running it, per generation path
COUNT_PATHS = {
    "/v1/chat/completions": "/v1/chat/completions/input_tokens",
    "/v1/responses": "/v1/responses/input_tokens",
    "/v1/messages": "/v1/messages/count_tokens",
}


class State(StrEnum):
    IDLE = "idle"
    RESTORING = "restoring"  # a saved state is loading into the slot
    QUEUED = "queued"  # sent, llama-server has not started it
    PREFILLING = "prefilling"
    DECODING = "decoding"
    SAVING = "saving"  # the state goes back to SSD


class Work(StrEnum):
    TURN = "turn"
    PREFIX = "prefix"  # a lead or shared prefix read alone and saved


class Upstream(Protocol):
    async def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any] | None: ...
    async def get_json(self, path: str) -> Any: ...


@dataclass
class Activity:
    work: Work
    key: str | None
    state: State  # the proxy's own phase; QUEUED once the request is with llama-server
    since: float
    count: tuple[str, dict[str, Any]] | None = None  # path and body that count its prompt
    total: int | None = None  # prompt tokens, counted once on demand
    meter: Meter | None = None


class SlotView(TypedDict):
    id: int
    state: State
    work: Work | None
    key: str | None  # the conversation, first 8 hex digits
    for_s: float | None  # seconds in the proxy's phase, or since the request was sent
    prompt_tokens: int | None  # in the slot so far, restored ones included
    prompt_total: int | None
    percent: float | None  # of the prompt in the slot
    decoded: int | None
    tokens_per_s: float | None  # prefill or decode rate since that phase began


class QueueView(TypedDict):
    work: Work
    key: str | None
    waiting_s: float


class Live:
    def __init__(self, n_slots: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._n = n_slots
        self._clock = clock
        self._ids = itertools.count()
        self._queue: dict[int, tuple[Work, str | None, float]] = {}
        self._slots: dict[int, Activity] = {}

    def waiting(self, work: Work, key: str | None) -> int:
        ticket = next(self._ids)
        self._queue[ticket] = (work, key, self._clock())
        return ticket

    def placed(self, ticket: int) -> None:
        self._queue.pop(ticket, None)

    def start(self, slot: int, work: Work, key: str | None, state: State) -> Activity:
        activity = Activity(work, key, state, self._clock())
        self._slots[slot] = activity
        return activity

    def phase(self, slot: int, state: State) -> None:
        if slot in self._slots:
            self._slots[slot].state = state
            self._slots[slot].since = self._clock()

    def done(self, slot: int) -> None:
        self._slots.pop(slot, None)

    async def _total(self, upstream: Upstream, a: Activity) -> int | None:
        if a.total is None and a.count is not None:
            path, body = a.count
            reply = await upstream.post_json(path, body)
            if reply is not None and isinstance(reply.get("input_tokens"), int):
                a.total = reply["input_tokens"]
            elif reply is not None and isinstance(reply.get("tokens"), list):
                a.total = len(reply["tokens"])
            a.count = None  # counted or failed: never asked twice
        return a.total

    async def view(self, upstream: Upstream | None) -> tuple[list[SlotView], list[QueueView]]:
        """Every slot and the turns waiting for one; llama-server is asked only when loaded."""
        now = self._clock()
        server: dict[int, dict[str, Any]] = {}
        if upstream is not None:
            raw = await upstream.get_json("/slots")
            if isinstance(raw, list):
                server = {s["id"]: s for s in raw if isinstance(s, dict) and "id" in s}
        views = []
        for i in range(self._n):
            views.append(await self._slot(i, self._slots.get(i), server.get(i, {}), now, upstream))
        queue = [
            QueueView(work=w, key=k[:8] if k else None, waiting_s=round(now - t, 1))
            for w, k, t in sorted(self._queue.values(), key=lambda q: q[2])
        ]
        return views, queue

    async def _slot(
        self,
        i: int,
        a: Activity | None,
        s: dict[str, Any],
        now: float,
        upstream: Upstream | None,
    ) -> SlotView:
        view = SlotView(
            id=i,
            state=a.state if a else State.IDLE,
            work=a.work if a else None,
            key=a.key[:8] if a and a.key else None,
            for_s=round(now - a.since, 1) if a else None,
            prompt_tokens=None,
            prompt_total=None,
            percent=None,
            decoded=None,
            tokens_per_s=None,
        )
        if a and a.state != State.QUEUED:
            return view  # the proxy's own phase: llama-server holds no request for this slot
        if not s.get("is_processing"):
            return view
        decoded = int((s.get("next_token") or [{}])[0].get("n_decoded", 0))
        cached = int(s.get("n_prompt_tokens", 0))
        view["prompt_tokens"], view["decoded"] = cached, decoded
        if decoded == 0:
            view["state"] = State.PREFILLING
            total = await self._total(upstream, a) if a and upstream else None
            view["prompt_total"] = total
            if total:
                view["percent"] = round(min(100.0, 100 * cached / total), 1)
            elapsed = now - a.since if a else 0
            if elapsed > 0:
                view["tokens_per_s"] = round(
                    int(s.get("n_prompt_tokens_processed", 0)) / elapsed, 1
                )
        else:
            view["state"] = State.DECODING
            first = a.meter.first_delta if a and a.meter else None
            if first is not None and now > first and decoded > 1:
                view["tokens_per_s"] = round((decoded - 1) / (now - first), 1)
        return view
