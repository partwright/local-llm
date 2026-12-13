"""Generation speed per model and server parameters. Every turn appends one JSON line, so a
crash costs at most a torn last line and history can be regrouped later; summaries are computed
on read. A rate is total tokens over total time, never a mean of per-request rates, which would
weigh a 10-token reply like a 10k-token one."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

from .launch import ServerParams
from .meter import Timing

log = logging.getLogger(__name__)
# context length decides decode speed more than anything else a request controls
CTX_BUCKETS = (8_192, 32_768, 65_536, 98_304)


@dataclass(frozen=True)
class Sample:
    ts: float
    model: str
    server: ServerParams
    endpoint: str
    streams: int  # most generations running at once during this turn, itself included
    timing: Timing


class Group(TypedDict):
    model: str
    server: ServerParams
    source: str
    streams: int
    context: str  # bucket of prompt tokens seen, cached included
    turns: int
    prompt_tokens: int
    prompt_tokens_per_s: float | None
    decode_tokens: int
    decode_tokens_per_s: float | None


def context_bucket(tokens: int) -> str:
    lower = 0
    for upper in CTX_BUCKETS:
        if tokens <= upper:
            return f"{lower // 1024}-{upper // 1024}k"
        lower = upper
    return f"{lower // 1024}k+"


def _rate(tokens: int, ms: float) -> float | None:
    return round(tokens / ms * 1000, 2) if ms > 0 else None


class SpeedLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def append(self, sample: Sample) -> None:
        line = json.dumps(asdict(sample))
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as f:
                f.write(line + "\n")

    def samples(self) -> list[Sample]:
        if not self._path.exists():
            return []
        out = []
        for line in self._path.read_text().splitlines():
            try:
                raw = json.loads(line)
                raw["timing"] = Timing(**raw["timing"])
                out.append(Sample(**raw))
            except (ValueError, TypeError, KeyError):
                log.warning("skipped a bad line in %s", self._path)
        return out

    def summary(self, model: str | None = None) -> list[Group]:
        sums: dict[str, list[int | float]] = {}
        keys: dict[str, tuple[str, ServerParams, str, int, str]] = {}
        for s in self.samples():
            if model and s.model != model:
                continue
            t = s.timing
            ctx = context_bucket(t.cache_n + t.prompt_n)
            key = json.dumps([s.model, s.server, t.source, s.streams, ctx], sort_keys=True)
            keys[key] = (s.model, s.server, t.source, s.streams, ctx)
            acc = sums.setdefault(key, [0, 0, 0.0, 0, 0.0])
            acc[0] += 1
            acc[1] += t.prompt_n
            acc[2] += t.prompt_ms
            acc[3] += t.predicted_n
            acc[4] += t.predicted_ms
        groups = []
        for key, (m, server, source, streams, ctx) in keys.items():
            n, pn, pms, dn, dms = sums[key]
            groups.append(
                Group(
                    model=m,
                    server=server,
                    source=source,
                    streams=streams,
                    context=ctx,
                    turns=int(n),
                    prompt_tokens=int(pn),
                    prompt_tokens_per_s=_rate(int(pn), pms),
                    decode_tokens=int(dn),
                    decode_tokens_per_s=_rate(int(dn), dms),
                )
            )
        return sorted(groups, key=lambda g: (g["model"], g["source"], g["streams"], g["context"]))
