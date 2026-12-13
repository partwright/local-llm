"""Generation speed per model and server parameters, reduced as turns finish. Each group keeps
token and time sums, so adding a turn is exact and a rate is total tokens over total time; a
mean of per-turn rates would weigh a 10-token reply like a 10k-token one. The file is the dict
the proxy holds, replaced atomically after every turn."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TypedDict

from .launch import ServerParams
from .meter import Timing

log = logging.getLogger(__name__)
# context length decides decode speed more than anything else a request controls; changing the
# buckets splits groups, so old totals stay under their old labels
CTX_BUCKETS = (8_192, 32_768, 65_536, 98_304)


class Totals(TypedDict):
    model: str
    server: ServerParams
    source: str  # server: llama-server's timings; measured: the proxy timed the stream
    streams: int  # most generations running at once during a turn, itself included
    context: str  # bucket of prompt tokens, cached included
    turns: int
    cache_tokens: int
    prompt_tokens: int
    prompt_ms: float
    decode_tokens: int
    decode_ms: float


class Group(Totals):
    prompt_tokens_per_s: float | None
    decode_tokens_per_s: float | None


def context_bucket(tokens: int) -> str:
    lower = 0
    for upper in CTX_BUCKETS:
        if tokens <= upper:
            return f"{lower // 1024}-{upper // 1024}k"
        lower = upper
    return f"{lower // 1024}k+"


def _key(t: Totals) -> str:
    return json.dumps(
        [t["model"], t["server"], t["source"], t["streams"], t["context"]], sort_keys=True
    )


def _rate(tokens: int, ms: float) -> float | None:
    return round(tokens / ms * 1000, 2) if ms > 0 else None


class SpeedStats:
    """Mutated on the event loop only, so it needs no lock."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._groups: dict[str, Totals] = {}
        if not path.exists():
            return
        try:
            stored: list[Totals] = json.loads(path.read_text())
        except ValueError:
            bad = path.with_suffix(".bad")
            os.replace(path, bad)
            log.error("unreadable speed stats moved to %s; starting empty", bad)
            return
        self._groups = {_key(t): t for t in stored}

    def record(self, model: str, server: ServerParams, streams: int, timing: Timing) -> None:
        empty = Totals(
            model=model,
            server=server,
            source=timing.source,
            streams=streams,
            context=context_bucket(timing.cache_n + timing.prompt_n),
            turns=0,
            cache_tokens=0,
            prompt_tokens=0,
            prompt_ms=0.0,
            decode_tokens=0,
            decode_ms=0.0,
        )
        t = self._groups.setdefault(_key(empty), empty)
        t["turns"] += 1
        t["cache_tokens"] += timing.cache_n
        t["prompt_tokens"] += timing.prompt_n
        t["prompt_ms"] += timing.prompt_ms
        t["decode_tokens"] += timing.predicted_n
        t["decode_ms"] += timing.predicted_ms
        self._save()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self._groups.values()), indent=1))
        os.replace(tmp, self._path)

    def summary(self, model: str | None = None) -> list[Group]:
        groups = [
            Group(
                **t,
                prompt_tokens_per_s=_rate(t["prompt_tokens"], t["prompt_ms"]),
                decode_tokens_per_s=_rate(t["decode_tokens"], t["decode_ms"]),
            )
            for t in self._groups.values()
            if model is None or t["model"] == model
        ]
        return sorted(groups, key=lambda g: (g["model"], g["source"], g["streams"], g["context"]))
