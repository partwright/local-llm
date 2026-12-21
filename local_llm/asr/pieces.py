"""The owner's words as sherpa-onnx hotwords: each spelled in the model's SentencePiece pieces from
`tokens.txt`, since the export ships no SentencePiece model (coderote's Words.kt)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

WORD_START = "▁"  # SentencePiece's word start
HOTWORD_BREAK = "/"  # sherpa-onnx splits a stream's hotwords here
WORD_MAX = 60


class Pieces:
    """A BPE vocabulary as `piece id` lines; its trainer lists pieces in the order it learned the
    merges, so an id is a merge rank."""

    def __init__(self, ranks: dict[str, int]) -> None:
        self._ranks = ranks

    @staticmethod
    def parse(lines: list[str]) -> Pieces:
        """The piece is everything before the line's last space: `▁` alone is a piece too."""
        ranks = {}
        for line in lines:
            piece, space, rank = line.rstrip("\n").rpartition(" ")
            if space and piece and rank.isdigit():
                ranks[piece] = int(rank)
        return Pieces(ranks)

    @staticmethod
    def read(path: Path) -> Pieces:
        return Pieces.parse(path.read_text(encoding="utf-8").splitlines())

    def encode(self, phrase: str) -> list[str] | None:
        """The pieces SentencePiece would cut the phrase into; None when a character is unknown."""
        out: list[str] = []
        for word in phrase.split():
            pieces = self._word(word)
            if pieces is None:
                return None
            out += pieces
        return out or None

    def _word(self, word: str) -> list[str] | None:
        # BPE as SentencePiece runs it: always merge the adjacent pair learned first.
        symbols = [WORD_START, *word]
        while True:
            ranked = [
                (self._ranks[symbols[i] + symbols[i + 1]], i)
                for i in range(len(symbols) - 1)
                if symbols[i] + symbols[i + 1] in self._ranks
            ]
            if not ranked:
                break
            _, i = min(ranked)
            symbols[i : i + 2] = [symbols[i] + symbols[i + 1]]
        return symbols if all(s in self._ranks for s in symbols) else None


def clean(words: list[str] | tuple[str, ...]) -> list[str]:
    """Trimmed, single-spaced, each once, in order; no control characters or hotword breaks."""
    out: list[str] = []
    for w in words:
        kept = "".join(c for c in w if c.isprintable() and c != HOTWORD_BREAK)
        word = " ".join(kept.split())
        if word and len(word) <= WORD_MAX and word not in out:
            out.append(word)
    return out


@dataclass(frozen=True)
class Hotwords:
    lines: list[str]
    unspellable: list[str]

    def joined(self) -> str:
        return HOTWORD_BREAK.join(self.lines)


def hotwords(words: list[str], pieces: Pieces) -> Hotwords:
    """Each word also capitalised, since a sentence starts with one: pieces are cased."""
    lines: list[str] = []
    unspellable: list[str] = []
    for word in clean(words):
        forms = dict.fromkeys([word, word[0].upper() + word[1:]])
        spelled = [p for p in map(pieces.encode, forms) if p]
        if spelled:
            lines += [" ".join(p) for p in spelled]
        else:
            unspellable.append(word)
    return Hotwords(lines, unspellable)
