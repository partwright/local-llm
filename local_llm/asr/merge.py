"""Two recognisers on one utterance: frames go to both at once, and the end's text is the first's
words where they agree and both variants with their chances where they differ, for a model to
settle with the context it has: `включи {свет 93%|цвет 41%} в спальне` (docs/speech.md)."""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .protocols import Samples, Utterance, Word, Worded

NOTHING = "∅"  # a variant where that recogniser heard no word
_NOT_WORD = re.compile(r"[^\w]")


class MergeError(RuntimeError):
    pass


def key(text: str) -> str:
    """What two recognisers must both write to agree: case, ё and punctuation aside."""
    return _NOT_WORD.sub("", text.lower().replace("ё", "е"))


def align(a: list[str], b: list[str]) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment of two key lists: index pairs, None for a gap."""
    n, m = len(a), len(b)
    d = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            )
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


@dataclass(frozen=True)
class Run:
    """Agreed words (`b` empty) or a dispute between the two recognisers' words."""

    agreed: bool
    a: tuple[Word, ...]
    b: tuple[Word, ...]


def runs(a: list[Word], b: list[Word]) -> list[Run]:
    keyed_a = [w for w in a if key(w.text)]
    keyed_b = [w for w in b if key(w.text)]
    out: list[Run] = []
    pending_a: list[Word] = []
    pending_b: list[Word] = []
    for i, j in align([key(w.text) for w in keyed_a], [key(w.text) for w in keyed_b]):
        if i is not None and j is not None and key(keyed_a[i].text) == key(keyed_b[j].text):
            if pending_a or pending_b:
                out.append(Run(False, tuple(pending_a), tuple(pending_b)))
                pending_a, pending_b = [], []
            out.append(Run(True, (keyed_a[i],), ()))
            continue
        if i is not None:
            pending_a.append(keyed_a[i])
        if j is not None:
            pending_b.append(keyed_b[j])
    if pending_a or pending_b:
        out.append(Run(False, tuple(pending_a), tuple(pending_b)))
    return out


def chance(words: tuple[Word, ...]) -> int:
    """The least sure word's probability, in percent."""
    return round(100 * math.exp(min(w.logp for w in words)))


def variant(words: tuple[Word, ...]) -> str:
    if not words:
        return NOTHING
    return f"{' '.join(w.text for w in words)} {chance(words)}%"


def notation(a: list[Word], b: list[Word]) -> str:
    parts = []
    for run in runs(a, b):
        if run.agreed:
            parts.append(run.a[0].text)
        else:
            parts.append(f"{{{variant(run.a)}|{variant(run.b)}}}")
    return " ".join(parts)


class Together:
    """One utterance on two recognisers. Each frame goes to both at once; until the end the text
    is the first's, at the end the notation."""

    def __init__(self, first: Utterance, second: Utterance) -> None:
        for u in (first, second):
            if not callable(getattr(u, "words", None)):
                raise MergeError(f"{type(u).__name__} gives no words to merge")
        self._first, self._second = first, second
        self._pool = ThreadPoolExecutor(2, thread_name_prefix="merge")

    def accept(self, samples: Samples) -> str:
        other = self._pool.submit(self._second.accept, samples)
        text = self._first.accept(samples)
        other.result()
        return text

    def finish(self) -> str:
        other = self._pool.submit(self._second.finish)
        self._first.finish()
        other.result()
        a: Worded = self._first  # type: ignore[assignment]  # checked in __init__
        b: Worded = self._second  # type: ignore[assignment]
        return notation(list(a.words()), list(b.words()))

    def close(self) -> None:
        self._pool.shutdown(wait=True)
