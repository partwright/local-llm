"""The `wordfix` postprocess: replaces what a recogniser misheard with the owner's spelling, from the
replacement list. Port of coderote's WordFix.kt, same behaviour on the same list."""

from __future__ import annotations

import logging
import os
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from local_llm.asr import listed
from local_llm.asr.protocols import Fixed, Span

log = logging.getLogger(__name__)

_WORD = re.compile(r"[^\W_]+")  # \p{L}\p{N}

# What may stand between the words of one heard form.
_JOINS = frozenset({" ", "-", "- ", " - "})

# Russian case and number endings a borrowed word takes.
_ENDINGS = (
    "ами", "ями", "ого", "ому", "ыми", "ом", "ем", "ой", "ей", "ам", "ям", "ах", "ях", "ов", "ев",
    "ую", "ая", "ое", "ые", "ых", "ым", "ий", "а", "я", "у", "ю", "е", "и", "ы", "о", "ь", "й",
)  # fmt: skip

# Unstressed vowels merge and final consonants devoice, so spellings of one sound meet.
_SOUNDS = str.maketrans("ояэыйюбвгджз", "ааеииупфктшс", "ьъ")


@dataclass(frozen=True)
class Entry:
    """One line of the list: what to write, and the ways a recogniser hears it, cut into words."""

    canonical: str
    heard: tuple[tuple[str, ...], ...]


def parse(text: str) -> list[Entry]:
    """The list's text: `Canonical = heard | heard`, `#` comments, blank lines."""
    out = []
    for line in listed.lines(text):
        body = line.partition("#")[0].strip()
        if "=" not in body:
            continue
        canonical, _, rest = body.partition("=")
        canonical = canonical.strip()
        heard = tuple(
            w for w in (tuple(normal(m) for m in _WORD.findall(h)) for h in rest.split("|")) if w
        )
        if canonical and heard:
            out.append(Entry(canonical, heard))
    return out


def normal(word: str) -> str:
    return word.lower().replace("ё", "е")


def sound(word: str) -> str:
    out: list[str] = []
    for c in word.translate(_SOUNDS):
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


def distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a):
        row = [i + 1]
        for j, y in enumerate(b):
            row.append(min(prev[j + 1] + 1, row[j] + 1, prev[j] + (x != y)))
        prev = row
    return prev[-1]


class WordFix:
    """A heard word also matches with a Russian case ending ("в хердре"), which the canonical form
    drops; a word that sounds the same after vowel reduction and devoicing ("квадрот" for "кодрот")
    matches too, its span marked `sound`. The list is the owner's copy at `path` (re-read when the
    file changes), the seed shipped with the package until it exists, or `entries` from code."""

    def __init__(
        self,
        path: str | None = None,
        *,
        min_stem: int = 3,
        min_sound: int = 4,
        min_fuzzy: int = 6,
        entries: Iterable[Entry] | None = None,
    ) -> None:
        # min_stem: shortest stem left after cutting an ending; min_sound: shortest word matched by
        # sound alone, exactly; min_fuzzy: shortest word matched one sound off inside
        self.path = Path(path).expanduser() if path else None
        self.min_stem, self.min_sound, self.min_fuzzy = min_stem, min_sound, min_fuzzy
        self._lock = threading.Lock()
        self._seen: tuple[str, int, int, int] | None = None
        self._forms: list[_Form] = []
        self._by_stem: dict[str, list[int]] = {}
        self._by_ends: dict[tuple[str, str], list[int]] = {}
        self.size = 0  # entries in the list
        self._spellings: tuple[str, ...] = ()
        self._given = entries is not None
        if entries is not None:
            self._use(list(entries))
        self._reload()

    @classmethod
    def of(cls, text: str, *, min_stem: int = 3, min_sound: int = 4, min_fuzzy: int = 6) -> WordFix:
        """A fixer over a list given as text: the editor's "try on typed text", and tests."""
        return cls(entries=parse(text), min_stem=min_stem, min_sound=min_sound, min_fuzzy=min_fuzzy)

    def spellings(self) -> tuple[str, ...]:
        """What the list writes: the speaker's own terms, for a recogniser to favour."""
        self._reload()
        return self._spellings

    def apply(self, text: str) -> Fixed:
        self._reload()
        forms = self._forms
        words = list(_WORD.finditer(text))
        # Each word's stems and their sounds once, not once per form.
        stems = [self._stems(normal(w.group())) for w in words]
        sounds = [[sound(h) for h in hs] for hs in stems]
        out: list[str] = []
        spans: list[Span] = []
        length = copied = i = 0
        while i < len(words):
            near = [forms[k] for k in self._candidates(stems[i], sounds[i])]
            # A listed form anywhere beats one that only sounds like it.
            hit = next(
                (
                    (f, False)
                    for f in near
                    if self._match(f, words, i, text, stems, sounds) is False
                ),
                None,
            )
            if hit is None:
                hit = next(
                    (
                        (f, m)
                        for f in near
                        if (m := self._match(f, words, i, text, stems, sounds)) is not None
                    ),
                    None,
                )
            if hit is None:
                i += 1
                continue
            form, by_sound = hit
            first = words[i].start()
            last = words[i + len(form.words) - 1].end()
            out.append(text[copied:first])
            length += first - copied
            fixed = _cased(form.entry.canonical, words[i].group(), text[:first])
            out.append(fixed)
            spans.append(Span(length, length + len(fixed), text[first:last], by_sound))
            length += len(fixed)
            copied = last
            i += len(form.words)
        out.append(text[copied:])
        return Fixed("".join(out), tuple(spans))

    def _candidates(self, stems: list[str], sounds: list[str]) -> list[int]:
        """The forms whose first word this word can match, in list order: a shared stem, or a
        sound with the same first and last letter, which every sound match needs."""
        found: set[int] = set()
        for h in stems:
            found.update(self._by_stem.get(h, ()))
        for s in sounds:
            if s:
                found.update(self._by_ends.get((s[0], s[-1]), ()))
        return sorted(found)

    def _match(
        self,
        form: _Form,
        words: list[re.Match[str]],
        at: int,
        text: str,
        stems: list[list[str]],
        sounds: list[list[str]],
    ) -> bool | None:
        """None: no match; False: listed; True: by sound."""
        if at + len(form.words) > len(words):
            return None
        by_sound = False
        for k in range(len(form.words)):
            word = words[at + k]
            if k > 0 and text[words[at + k - 1].end() : word.start()] not in _JOINS:
                return None
            if any(h in form.stems[k] for h in stems[at + k]):
                continue
            if any(self._close(h, s) for h in sounds[at + k] for s in form.sounds[k]):
                by_sound = True
                continue
            return None
        return by_sound

    def _stems(self, word: str) -> list[str]:
        return [word] + [
            word[: -len(e)]
            for e in _ENDINGS
            if len(word) - len(e) >= self.min_stem and word.endswith(e)
        ]

    def _close(self, a: str, b: str) -> bool:
        # Short words sound like too many others: they match by sound only exactly. A longer one may
        # be one sound off inside, never at its ends ("проверь" is no "дровер").
        return (a == b and len(a) >= self.min_sound) or (
            min(len(a), len(b)) >= self.min_fuzzy
            and a[0] == b[0]
            and a[-1] == b[-1]
            and distance(a, b) <= 1
        )

    def _reload(self) -> None:
        if self._given:
            return
        file = self.path if self.path and self.path.exists() else listed.SEED
        st = os.stat(file)
        seen = (str(file), st.st_ino, st.st_mtime_ns, st.st_size)
        if seen == self._seen:
            return
        with self._lock:
            self._use(parse(file.read_text(encoding="utf-8")))
            self._seen = seen
        log.info("replacement list loaded: %d entries from %s", self.size, file)

    def _use(self, entries: list[Entry]) -> None:
        forms = [_Form(e, w, self._stems) for e in entries for w in e.heard]
        # Longest first, so "экшн клавиатура" wins over "экшн"; the sort is stable, as Kotlin's.
        forms.sort(key=lambda f: (-len(f.words), -sum(map(len, f.words))))
        by_stem: dict[str, list[int]] = {}
        by_ends: dict[tuple[str, str], list[int]] = {}
        for k, f in enumerate(forms):
            for h in f.stems[0]:
                by_stem.setdefault(h, []).append(k)
            for e in {(s[0], s[-1]) for s in f.sounds[0] if s}:
                by_ends.setdefault(e, []).append(k)
        self._forms, self._by_stem, self._by_ends = forms, by_stem, by_ends
        self.size = len(entries)
        self._spellings = tuple(dict.fromkeys(e.canonical for e in entries))


class _Form:
    def __init__(
        self, entry: Entry, words: tuple[str, ...], stems: Callable[[str], list[str]]
    ) -> None:
        self.entry = entry
        self.words = words
        self.stems = [stems(w) for w in words]
        self.sounds = [[sound(s) for s in st] for st in self.stems]


# A sentence's first word keeps its capital; elsewhere a capital is the recogniser's guess.
def _cased(canonical: str, heard: str, before: str) -> str:
    if heard[0].isupper() and canonical[0].islower() and _sentence_start(before):
        return canonical[0].title() + canonical[1:]
    return canonical


def _sentence_start(before: str) -> bool:
    tail = before.rstrip()
    return not tail or tail[-1] in ".!?"
