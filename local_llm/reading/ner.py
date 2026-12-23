"""Named entities in a text through a BERT token classifier (rubert-base-pii-ner): its WordPiece
tokenizer, windows over a long text, and pieces' B-/I- labels joined into spans, as anketa's
mask-ner module does it (WordPiece.kt, NerMasker.kt, Entities.kt). Offsets are code points."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# A model: token ids in, a row of label scores per token out.
Encode = Callable[[NDArray[np.int64]], NDArray[np.float32]]

OUTSIDE = "O"
CONTINUATION = "##"
MAX_WORD = 100  # BERT's max_input_chars_per_word: a longer word is one unknown piece
MARKERS = 2  # [CLS] and [SEP] around every window
# Java's Character.isWhitespace, which the Kotlin tokenizer splits on: Unicode spaces but the
# non-breaking ones, and the ASCII separators.
JAVA_SPACE = frozenset("\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f")
NO_BREAK = frozenset("\xa0  ")
PUNCTUATION = frozenset({"Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po"})
LETTER_OR_DIGIT = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Nd"})


@dataclass(frozen=True)
class Piece:
    """One model token and the characters of its word it covers."""

    id: int
    start: int
    end: int
    word: int


@dataclass(frozen=True)
class Entity:
    start: int
    end: int  # exclusive
    label: str  # the model's type, B-/I- dropped: FIRST_NAME, CITY, PASSPORT
    text: str


def _space(c: str) -> bool:
    if c in JAVA_SPACE:
        return True
    return unicodedata.category(c) in ("Zs", "Zl", "Zp") and c not in NO_BREAK


def _control(c: str) -> bool:
    return ord(c) <= 0x1F or 0x7F <= ord(c) <= 0x9F


def _punctuation(c: str) -> bool:
    code = ord(c)
    if 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126:
        return True
    return unicodedata.category(c) in PUNCTUATION


def letter_or_digit(c: str) -> bool:
    return unicodedata.category(c) in LETTER_OR_DIGIT


class WordPiece:
    """The BERT tokenizer of `tokenizer.json` as this model uses it: cased, accents kept, a split
    at spaces and at each punctuation mark, then greedy longest pieces with the `##` prefix."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.cls, self.sep, self.unknown = vocab["[CLS]"], vocab["[SEP]"], vocab["[UNK]"]

    @staticmethod
    def load(path: Path) -> WordPiece:
        return WordPiece(json.loads(path.read_text(encoding="utf-8"))["model"]["vocab"])

    def words(self, text: str) -> list[tuple[int, int]]:
        out, start = [], -1
        for i, c in enumerate(text):
            if _space(c) or _control(c):
                if start >= 0:
                    out.append((start, i))
                start = -1
            elif _punctuation(c):
                if start >= 0:
                    out.append((start, i))
                out.append((i, i + 1))
                start = -1
            elif start < 0:
                start = i
        if start >= 0:
            out.append((start, len(text)))
        return out

    def pieces(self, text: str, words: list[tuple[int, int]]) -> list[Piece]:
        out = []
        for index, (start, end) in enumerate(words):
            out.extend(self._split(text[start:end], start, index))
        return out

    def _split(self, word: str, offset: int, index: int) -> list[Piece]:
        whole = [Piece(self.unknown, offset, offset + len(word), index)]
        if len(word) > MAX_WORD:
            return whole
        out, start = [], 0
        while start < len(word):
            end, found = len(word), None
            while end > start:
                found = self.vocab.get((CONTINUATION if start else "") + word[start:end])
                if found is not None:
                    break
                end -= 1
            if found is None:
                return whole
            out.append(Piece(found, offset + start, offset + end, index))
            start = end
        return out


def labels(config: Path) -> list[str]:
    """config.json's id2label, by id."""
    id2label = json.loads(config.read_text(encoding="utf-8"))["id2label"]
    return [id2label[str(i)] for i in range(len(id2label))]


def label(
    encode: Encode, tokenizer: WordPiece, pieces: list[Piece], window: int, overlap: int
) -> NDArray[np.int64]:
    """Each piece's label index, read from the window in which it sits furthest from an edge."""
    out = np.zeros(len(pieces), np.int64)
    margin = np.full(len(pieces), -1)
    step, start = window - overlap, 0
    while start < len(pieces):
        end = min(len(pieces), start + window)
        ids = [tokenizer.cls, *(p.id for p in pieces[start:end]), tokenizer.sep]
        scores = encode(np.array([ids], np.int64)).reshape(len(ids), -1)
        for i in range(start, end):
            edge = min(i - start, end - 1 - i)
            if edge > margin[i]:
                margin[i] = edge
                out[i] = int(scores[i - start + 1].argmax())
        if end == len(pieces):
            break
        start += step
    return out


def spans(
    text: str,
    words: list[tuple[int, int]],
    pieces: list[Piece],
    found: Sequence[int],
    names: list[str],
    skip: Sequence[tuple[int, int]] = (),
) -> list[Entity]:
    """A word takes its first piece's label; B- starts an entity, I- of the same type continues
    it. A word starting inside a `skip` range is outside any entity: an earlier masker's find,
    read as context. A stray mark never starts one; trailing marks are cut from its end."""
    word_label: list[str | None] = [None] * len(words)
    for piece, index in zip(pieces, found, strict=True):
        if word_label[piece.word] is None:
            word_label[piece.word] = names[index]
    out: list[Entity] = []
    start = end = -1
    kind = ""

    def close() -> None:
        nonlocal start, end
        while end > start and not letter_or_digit(text[end - 1]):
            end -= 1
        if start >= 0 and end > start:
            out.append(Entity(start, end, kind, text[start:end]))
        start = -1

    for (w_start, w_end), name in zip(words, word_label, strict=True):
        if name is None or any(a <= w_start < b for a, b in skip):
            name = OUTSIDE
        entity = name.split("-", 1)[-1]
        if name == OUTSIDE:
            close()
        elif start < 0 and not any(letter_or_digit(c) for c in text[w_start:w_end]):
            pass
        elif name.startswith("I-") and start >= 0 and entity == kind:
            end = w_end
        else:
            close()
            start, end, kind = w_start, w_end, entity
    close()
    return out


@dataclass(frozen=True)
class Found:
    entities: list[Entity]
    tokens: int


def find(
    text: str,
    encode: Encode,
    tokenizer: WordPiece,
    names: list[str],
    window: int,
    overlap: int,
    skip: Sequence[tuple[int, int]] = (),
) -> Found:
    if not text.strip():
        return Found([], 0)
    words = tokenizer.words(text)
    pieces = tokenizer.pieces(text, words)
    found = label(encode, tokenizer, pieces, window, overlap).tolist()
    return Found(spans(text, words, pieces, found, names, skip), len(pieces))
