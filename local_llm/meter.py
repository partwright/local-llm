"""Prefill and decode timings of one reply, read as it streams by: llama-server's own `timings`
where the endpoint reports them (Chat Completions, Messages), else measured from arrival times
and the final usage (Responses reports no timings)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

MAX_BUFFER = 4 << 20  # a non-streamed body is parsed whole; bigger ones are skipped


class Source(StrEnum):
    SERVER = "server"  # llama-server's timings
    MEASURED = "measured"  # proxy clock: first delta to last chunk


@dataclass(frozen=True)
class Timing:
    source: Source
    cache_n: int  # prompt tokens reused from the slot
    prompt_n: int  # prompt tokens processed
    prompt_ms: float
    predicted_n: int
    predicted_ms: float


def _is_delta(event: dict[str, Any]) -> bool:
    kind = event.get("type")
    if isinstance(kind, str) and kind.endswith("delta") and kind != "message_delta":
        return True
    choices = event.get("choices")
    return bool(choices) and bool(choices[0].get("delta"))


def _usage(event: dict[str, Any]) -> dict[str, Any] | None:
    response = event.get("response")
    if isinstance(response, dict) and isinstance(response.get("usage"), dict):
        return response["usage"]  # Responses: response.completed
    usage = event.get("usage")
    return usage if isinstance(usage, dict) and "input_tokens" in usage else None


class Meter:
    def __init__(self, sent: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._sent = sent
        self._clock = clock
        self._buf = b""
        self._streamed = False
        self._first_delta: float | None = None
        self._last: float | None = None
        self._timings: dict[str, Any] | None = None
        self._usage: dict[str, Any] | None = None

    @property
    def first_delta(self) -> float | None:
        """When the first generated text arrived, on the meter's clock."""
        return self._first_delta

    def feed(self, chunk: bytes) -> None:
        now = self._clock()
        self._last = now
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            if line.startswith(b"data:"):
                self._streamed = True
                self._event(line[5:].strip(), now)
        if len(self._buf) > MAX_BUFFER:
            self._buf = b""

    def _event(self, data: bytes, now: float) -> None:
        if not data.startswith(b"{"):
            return
        try:
            event = json.loads(data)
        except ValueError:
            return
        self._read(event)
        if self._first_delta is None and _is_delta(event):
            self._first_delta = now

    def _read(self, obj: dict[str, Any]) -> None:
        if isinstance(obj.get("timings"), dict):
            self._timings = obj["timings"]
        self._usage = _usage(obj) or self._usage

    def result(self) -> Timing | None:
        if not self._streamed and self._buf.strip().startswith(b"{"):
            try:
                self._read(json.loads(self._buf))
            except ValueError:
                pass
        t = self._timings
        if t is not None:
            return Timing(
                Source.SERVER,
                int(t.get("cache_n", 0)),
                int(t["prompt_n"]),
                float(t["prompt_ms"]),
                int(t["predicted_n"]),
                float(t["predicted_ms"]),
            )
        u = self._usage
        if not (self._streamed and u and self._first_delta and self._last):
            return None  # a non-streamed reply without timings cannot be split
        cached = int((u.get("input_tokens_details") or {}).get("cached_tokens", 0))
        predicted = int(u.get("output_tokens", 0))
        if predicted < 2:
            return None
        return Timing(
            Source.MEASURED,
            cached,
            int(u.get("input_tokens", 0)) - cached,
            (self._first_delta - self._sent) * 1000,
            predicted,
            (self._last - self._first_delta) * 1000,
        )
