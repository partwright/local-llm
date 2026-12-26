"""The speech seams' contracts: a recogniser streams text from audio frames, a postprocess fixes
the text it heard. Mirrors coderote's SpeechToText and Utterance, so its recognisers port whole."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

RATE = 16_000  # Hz, mono: what every recogniser here takes

# typecode "f": a frame's f32 LE bytes load without a copy loop, and the contract needs no numpy,
# whose Android wheel is unknown
Samples = array


class Utterance(Protocol):
    """One dictation. Each call returns the whole text so far, which may rewrite its open tail."""

    def accept(self, samples: Samples) -> str: ...

    def finish(self) -> str: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Word:
    """A heard word: seconds from the utterance's start, and the log-probability of its least sure
    letter-bearing token; None from an engine that gives text only. `cut`: a part ended after it, so
    its full stop may be the cut's, not the speaker's."""

    text: str
    start: float
    end: float
    logp: float | None
    cut: bool = False


@runtime_checkable
class Worded(Protocol):
    """An utterance that also gives its words, once `finish` has returned."""

    def words(self) -> tuple[Word, ...]: ...


@runtime_checkable
class Detailed(Protocol):
    """A recogniser that saves work when no client gets its words' times or chances."""

    def want(self, timestamps: bool, probabilities: bool) -> None: ...


class Recogniser(Protocol):
    """A loaded model; `start` opens one utterance, `close` frees the model."""

    def start(self, words: tuple[str, ...] = ()) -> Utterance: ...

    def close(self) -> None: ...


@runtime_checkable
class Paced(Protocol):
    """An utterance whose pause closes a part, and which can show its open part as a draft: both
    set before the first frame, `None` keeping the recogniser's own."""

    def pace(self, pause: float | None, draft: float | None) -> None: ...


@runtime_checkable
class Lingual(Protocol):
    """A recogniser whose languages change between utterances: the start one first."""

    def languages(self) -> tuple[str, ...]: ...

    def known_languages(self) -> tuple[str, ...]: ...

    def set_languages(self, codes: tuple[str, ...]) -> None: ...


@dataclass(frozen=True)
class Span:
    """A replaced stretch of the fixed text; `sound`: matched by sound, not a listed form."""

    start: int
    end: int
    heard: str
    sound: bool


@dataclass(frozen=True)
class Fixed:
    text: str
    spans: tuple[Span, ...] = ()


class Postprocess(Protocol):
    def apply(self, text: str) -> Fixed: ...
