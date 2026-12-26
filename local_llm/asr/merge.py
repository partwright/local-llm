"""Several engines on one utterance: recognisers that take every frame at once, and engines whose
text the client sends (Yandex's, from alisa). The end's text is the first engine's words where all
agree, and every engine's variant where any differs, for a model to settle with the context it
has: `включи <свет|цвет|свет> в спальне`; each recogniser's words keep their times and doubt
beside it, each switchable per recogniser (docs/speech.md)."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

from . import numbers
from .protocols import Fixed, Samples, Utterance, Word, Worded

NOTHING = "∅"  # a variant where that engine heard no word
OPEN, CLOSE = "<", ">"  # around a dispute's variants
STOPS = (".", "!", "?", "…")
_DISPUTE = re.compile(r"<([^<>|]*(?:\|[^<>|]*)+)>")
_NOT_WORD = re.compile(r"[^\w]")


class MergeError(RuntimeError):
    pass


def key(text: str) -> str:
    """What two engines must both write to agree: case, ё and punctuation aside, a spelled
    number as its digits."""
    spelled = numbers.value(text.split())
    if spelled is not None:
        return str(spelled)
    return _NOT_WORD.sub("", text.lower().replace("ё", "е"))


def text_words(text: str) -> list[Word]:
    """An engine that gives text only: its words, untimed and without a chance."""
    return [Word(w, 0.0, 0.0, None) for w in text.split()]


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


def slots(pivot: list[Word], other: list[Word]) -> list[list[Word]]:
    """`other`'s words by the first engine's positions: slot i holds what it wrote before pivot
    word i and in its place; the last slot, what it wrote after all of them."""
    out: list[list[Word]] = [[] for _ in range(len(pivot) + 1)]
    pending: list[Word] = []
    for i, j in align([key(w.text) for w in pivot], [key(w.text) for w in other]):
        if j is not None:
            pending.append(other[j])
        if i is not None:
            out[i], pending = pending, []
    out[len(pivot)] = pending
    return out


@dataclass(frozen=True)
class Run:
    """One agreed word, or a dispute: each engine's words over the same stretch, in engine order."""

    agreed: bool
    variants: tuple[tuple[Word, ...], ...]


def runs(engines: list[list[Word]]) -> list[Run]:
    keyed = [[w for w in numbers.group(words) if key(w.text)] for words in engines]
    pivot, others = keyed[0], keyed[1:]
    by_slot = [slots(pivot, other) for other in others]
    out: list[Run] = []
    open_run: list[list[Word]] | None = None
    for i in range(len(pivot) + 1):
        mine = [pivot[i]] if i < len(pivot) else []
        theirs = [s[i] for s in by_slot]
        agreed = bool(mine) and all(
            len(t) == 1 and key(t[0].text) == key(mine[0].text) for t in theirs
        )
        if agreed:
            if open_run is not None:
                out.append(Run(False, tuple(tuple(v) for v in open_run)))
                open_run = None
            out.append(Run(True, ((pivot[i],), *(tuple(t) for t in theirs))))
            continue
        if not mine and not any(theirs):
            continue
        if open_run is None:
            open_run = [[] for _ in engines]
        open_run[0] += mine
        for n, t in enumerate(theirs, 1):
            open_run[n] += t
    if open_run is not None:
        out.append(Run(False, tuple(tuple(v) for v in open_run)))
    return out


def variant(words: tuple[Word, ...]) -> str:
    return " ".join(w.text for w in words) if words else NOTHING


def settled(variants: tuple[tuple[Word, ...], ...], agree: int) -> tuple[Word, ...] | None:
    """A dispute's variant that at least `agree` engines wrote alike, by key, spelled by the first
    of them; None below 2, below that count, or on a tie. Engines that heard nothing there never
    settle it: two recognisers that missed a phrase would erase what Yandex heard of it."""
    if agree < 2:
        return None
    alike: dict[tuple[str, ...], list[tuple[Word, ...]]] = {}
    for words in variants:
        if words:
            alike.setdefault(tuple(key(w.text) for w in words), []).append(words)
    if not alike:
        return None
    sizes = sorted((len(group) for group in alike.values()), reverse=True)
    if sizes[0] < agree or (len(sizes) > 1 and sizes[1] == sizes[0]):
        return None
    return max(alike.values(), key=len)[0]


def ends(text: str) -> bool:
    return text.rstrip("\"'»”)").endswith(STOPS)


def unstopped(engines: list[list[Word]]) -> list[list[Word]]:
    """The first engine's words without the full stops a part's cut gave it: one after a `cut`
    word stays only if an engine that punctuates also stops there. The last word keeps its own."""
    first, others = engines[0], [e for e in engines[1:] if any(ends(w.text) for w in e)]
    if not others or not any(w.cut for w in first):
        return engines
    heard: list[list[Word]] = [[] for _ in first]  # what the others wrote in each word's place
    for other in others:
        for i, j in align([key(w.text) for w in first], [key(w.text) for w in other]):
            if i is not None and j is not None and key(first[i].text) == key(other[j].text):
                heard[i].append(other[j])
    out = list(first)
    for i, word in enumerate(first[:-1]):
        if not (word.cut and word.text.endswith(".") and heard[i]):
            continue
        if any(ends(w.text) for w in heard[i]):
            continue
        out[i] = replace(word, text=word.text.rstrip("."))
        after = out[i + 1]
        if any(w.text[:1].islower() for w in heard[i + 1]):
            out[i + 1] = replace(after, text=after.text[:1].lower() + after.text[1:])
    return [out, *engines[1:]]


def collapsed(fixed: Fixed) -> Fixed:
    """Disputes the replacement list settled, as their one spelling: it runs over the merged text,
    so «код рот» and "Codrad" both become Coderote inside the marks."""
    text, spans, copied = "", [], 0

    def keep(start: int, end: int) -> None:
        nonlocal text
        shift = len(text) - start
        for s in fixed.spans:
            if start <= s.start and s.end <= end:
                spans.append(replace(s, start=s.start + shift, end=s.end + shift))
        text += fixed.text[start:end]

    for m in _DISPUTE.finditer(fixed.text):
        variants = m[1].split("|")
        if NOTHING in variants or len({key(v) for v in variants}) > 1 or not key(variants[0]):
            continue
        keep(copied, m.start())
        keep(m.start(1), m.start(1) + len(variants[0]))
        copied = m.end()
    keep(copied, len(fixed.text))
    return Fixed(text, tuple(spans))


def notation(engines: list[list[Word]], agree: int = 0) -> str:
    """The merged text; the first engine sets the agreed words' spelling. With `agree`, a dispute
    that many engines settle alike is their words, without the others'."""
    if not engines:
        return ""
    parts = []
    for run in runs(unstopped(engines)):
        if run.agreed:
            parts.append(run.variants[0][0].text)
        elif (words := settled(run.variants, agree)) is not None:
            parts += [w.text for w in words]
        else:
            parts.append(OPEN + "|".join(variant(v) for v in run.variants) + CLOSE)
    return " ".join(parts)


def lead(words: list[Word], skip: frozenset[str]) -> list[Word]:
    """Without the leading words in `skip`, by key: a wake word one engine hears and another's
    text already lacks would open every merge with a dispute."""
    n = 0
    while n < len(words) and key(words[n].text) in skip:
        n += 1
    return words[n:]


@dataclass(frozen=True)
class Shown:
    """Which of a recogniser's word fields the client gets; with neither, no words at all, since
    they would only repeat its text."""

    timestamps: bool = True
    probabilities: bool = True

    def words(self, words: list[Word]) -> list[dict[str, Any]] | None:
        if not (self.timestamps or self.probabilities):
            return None
        out = []
        for w in words:
            word: dict[str, Any] = {"text": w.text}
            if self.timestamps:
                word |= {"start": w.start, "end": w.end}
            if self.probabilities:
                word["logp"] = w.logp
            out.append(word)
        return out


class Together:
    """One utterance on several recognisers, each taking every frame at once; engines that give
    text only are added with `add` before the end. Until the end the text is the first's. Words
    in `skip` are cut from the start of every engine's final text before the merge; a dispute
    `agree` engines settle alike is settled (`notation`)."""

    def __init__(
        self,
        names: list[str],
        utterances: list[Utterance],
        skip: tuple[str, ...] = (),
        agree: int = 0,
        shown: list[Shown] | None = None,
    ) -> None:
        self._names, self._utterances = names, utterances
        self._skip = frozenset(key(word) for word in skip)
        self._agree = agree
        self._shown = shown or [Shown() for _ in utterances]
        if len(utterances) > 1:
            self._worded()
        self._texts: dict[str, str] = {}
        self._pool = ThreadPoolExecutor(max(1, len(utterances)), thread_name_prefix="merge")
        # Each engine's text and, from a recogniser that gives them, its words with their doubt.
        self.engines: dict[str, dict[str, Any]] = {}

    def _worded(self) -> None:
        """A merge needs every recogniser's words."""
        for name, u in zip(self._names, self._utterances, strict=True):
            if not isinstance(u, Worded):
                raise MergeError(f"recogniser {name!r} gives no words to merge")

    def add(self, name: str, text: str) -> None:
        if name in self._names:
            raise MergeError(f"engine {name!r} is already a recogniser here")
        self._worded()
        self._texts[name] = text

    def accept(self, samples: Samples) -> str:
        texts = list(self._pool.map(lambda u: u.accept(samples), self._utterances))
        return texts[0] if texts else ""

    def finish(self) -> str:
        finals = list(self._pool.map(lambda u: u.finish(), self._utterances))
        heard = [list(u.words()) if isinstance(u, Worded) else None for u in self._utterances]
        for name, final, words, shown in zip(self._names, finals, heard, self._shown, strict=True):
            self.engines[name] = {"text": final}
            listed = shown.words(words) if words is not None else None
            if listed is not None:
                self.engines[name]["words"] = listed
        self.engines |= {name: {"text": text} for name, text in self._texts.items()}
        if len(self.engines) == 1 and finals:
            # One recogniser: its own text, nothing to merge.
            if not self._skip:
                return finals[0]
            return " ".join(w.text for w in lead(text_words(finals[0]), self._skip))
        merged = [w or [] for w in heard] + [text_words(t) for t in self._texts.values()]
        return notation([lead(words, self._skip) for words in merged], self._agree)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
