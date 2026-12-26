"""GigaAM v4 through sherpa-onnx: Silero closes a part at each pause and GigaAM, an offline model,
recognises it whole while the speaker goes on (coderote's SherpaSpeech.kt); with a draft, the open
part is recognised again every so often, its text shown until the part closes. Parts a short
silence apart are then recognised once more as one: alone, a fragment gets a full stop and often
the wrong alphabet (docs/speech.md, "Joined parts"). The model loads on the first `start` and
`close` frees it; sherpa-onnx is imported only then."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from .models import ModelFiles
from .pieces import Pieces, clean, hotwords
from .protocols import RATE, Samples, Word

log = logging.getLogger(__name__)

# Facts of GigaAM's and Silero's formats; a part ends at a 0.3 s pause unless a stream sets one,
# and never exceeds 20 s.
ENCODER = "encoder.int8.onnx"
DECODER = "decoder.onnx"
JOINER = "joiner.onnx"
TOKENS = "tokens.txt"
VOICE = "silero_vad.onnx"
FEATURES = 80
WINDOW = 512
PAUSE_S = 0.3
LONGEST_S = 20.0
JOIN_S = 2.0
PAD_S = 0.25  # audio kept round a joined stretch: Silero cuts into a word's first sounds
GREEDY = "greedy_search"
BEAM = "modified_beam_search"  # greedy has no paths for hotwords to favour
MODEL_TYPE = "nemo_transducer"


class Sherpa:
    """`words`: favoured in every utterance beside each start's own, `boost` added per matching
    piece on a beam path; any word switches the decoder to beam search until the next load.
    `join`: parts with less silence than this between them are recognised again as one, 0: never."""

    def __init__(
        self,
        model: ModelFiles,
        threads: int = 4,
        words: list[str] | tuple[str, ...] = (),
        boost: float = 1.5,
        join: float = JOIN_S,
    ) -> None:
        self.model = model
        self.threads = threads
        self.words = clean(words)
        self.boost = boost
        self.join = join
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._beam = False
        self._pieces: Pieces | None = None

    def start(self, words: tuple[str, ...] = ()) -> Dictating:
        wanted = clean([*self.words, *words])
        with self._lock:
            if self._recognizer is None or (wanted and not self._beam):
                self._load(beam=bool(wanted))
            assert self._pieces is not None
            spelled = hotwords(wanted, self._pieces)
            if spelled.unspellable:
                log.warning("%d words GigaAM cannot spell: no hotwords", len(spelled.unspellable))
            return Dictating(self, self._recognizer, spelled.joined(), self.join)

    def _load(self, beam: bool) -> None:
        self.model.require()
        import sherpa_onnx  # pyright: ignore[reportMissingImports]  # the asr extra

        began = time.monotonic()
        m = self.model.path
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(m(ENCODER)),
            decoder=str(m(DECODER)),
            joiner=str(m(JOINER)),
            tokens=str(m(TOKENS)),
            num_threads=self.threads,
            sample_rate=RATE,
            feature_dim=FEATURES,
            decoding_method=BEAM if beam else GREEDY,
            hotwords_score=self.boost,
            model_type=MODEL_TYPE,
        )
        self._beam = beam
        self._pieces = Pieces.read(m(TOKENS))
        log.info("GigaAM loaded in %.2f s, %s", time.monotonic() - began, BEAM if beam else GREEDY)

    def voice(self, pause: float = PAUSE_S) -> Any:
        import sherpa_onnx  # pyright: ignore[reportMissingImports]

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(self.model.path(VOICE))
        config.silero_vad.min_silence_duration = pause
        config.silero_vad.max_speech_duration = LONGEST_S
        config.silero_vad.window_size = WINDOW
        config.sample_rate = RATE
        config.num_threads = 1
        return sherpa_onnx.VoiceActivityDetector(config)

    def close(self) -> None:
        with self._lock:
            self._recognizer = self._pieces = None  # the bindings free it with the last reference


def words_of(
    tokens: list[str], times: list[float], logps: list[float], offset: float
) -> list[Word]:
    """sherpa's tokens (a space or "▁" starts a word) as words; a word's doubt is its least sure
    token with a letter or digit, since a punctuation token's doubt is about the comma."""
    out: list[Word] = []
    for token, at, logp in zip(tokens, times, logps or [0.0] * len(tokens), strict=False):
        t = offset + at
        known = logp if any(c.isalnum() for c in token) else 0.0
        if token.startswith((" ", "▁")) or not out:
            out.append(Word(token.lstrip(" ▁"), t, t, known))
        else:
            last = out[-1]
            doubt = known if last.logp is None else min(last.logp, known)
            out[-1] = Word(last.text + token, last.start, t, doubt)
    return [w for w in out if w.text]


def join_parts(parts: list[str]) -> str:
    return " ".join(p.strip() for p in parts if p.strip())


@dataclass
class Stretch:
    """Parts close enough to be one phrase, in samples from the utterance's start: their own texts
    until the whole is recognised."""

    start: int
    end: int
    texts: list[str] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)


class Dictating:
    def __init__(self, owner: Sherpa, recognizer: Any, hotwords: str, join: float = 0.0) -> None:
        self._owner = owner
        self._recognizer = recognizer
        self._hotwords = hotwords
        self._detector: Any = owner.voice()
        self._draft_every = 0  # samples of open part between drafts; 0: no drafts
        self._drafted = 0  # the open part's length at its last draft
        self._draft = ""
        self._join = round(join * RATE)
        self._audio = Samples("f")  # what a joined stretch is recognised from: 64 KB a second
        self._stretches: list[Stretch] = []
        # One thread beside the stream's: the line goes on while a stretch is recognised again.
        self._again = ThreadPoolExecutor(1, thread_name_prefix="gigaam-join")
        self._joining: list[Future[None]] = []
        self._tail = Samples("f")  # Silero reads whole windows; the rest waits for more

    def pace(self, pause: float | None, draft: float | None) -> None:
        if pause is not None:
            self._detector = self._owner.voice(pause)
        self._draft_every = round(draft * RATE) if draft else 0

    def accept(self, samples: Samples) -> str:
        if self._join:
            self._audio.extend(samples)
        whole = self._tail + samples
        at = 0
        while len(whole) - at >= WINDOW:
            self._detector.accept_waveform(whole[at : at + WINDOW])
            at += WINDOW
            self._drain()
        self._tail = whole[at:]
        if self._draft_every and self._detector.is_speech_detected():
            open_part = self._detector.current_segment.samples
            if len(open_part) - self._drafted >= self._draft_every:
                self._draft = str(self._decode(open_part).text)
                self._drafted = len(open_part)
        return self._text()

    def finish(self) -> str:
        if self._tail:  # padded with silence to a whole window
            silence = Samples("f", bytes(4 * (WINDOW - len(self._tail))))
            self._detector.accept_waveform(self._tail + silence)
            self._tail = Samples("f")
        self._detector.flush()
        self._drain()
        self._draft = ""
        self._rejoin(len(self._audio))
        for joining in self._joining:
            joining.result()
        return self._text()

    def words(self) -> tuple[Word, ...]:
        return tuple(w for s in self._stretches for w in s.words)

    def close(self) -> None:
        self._again.shutdown(wait=True, cancel_futures=True)
        self._detector = None

    def _text(self) -> str:
        return join_parts([*(t for s in self._stretches for t in s.texts), self._draft])

    def _drain(self) -> None:
        while not self._detector.empty():
            front = self._detector.front
            start, end = front.start, front.start + len(front.samples)
            text, words = self._recognise(front.samples, start)
            last = self._stretches[-1] if self._stretches else None
            if last is None or not self._near(last, start, end):
                self._rejoin(start)
                last = Stretch(start, end)
                self._stretches.append(last)
            last.end = end
            last.texts.append(text)
            last.words += words
            self._detector.pop()
            self._draft, self._drafted = "", 0

    def _near(self, last: Stretch, start: int, end: int) -> bool:
        if not self._join:
            return False
        return start - last.end < self._join and end - last.start <= LONGEST_S * RATE

    def _rejoin(self, before: int) -> None:
        """The last stretch, over: recognised again as one if several parts made it. `before`:
        where the next begins, which its padding never reaches."""
        if not self._stretches or len(self._stretches[-1].texts) < 2:
            return
        stretch = self._stretches[-1]
        pad = round(PAD_S * RATE)
        after = self._stretches[-2].end if len(self._stretches) > 1 else 0
        start = max(after, stretch.start - pad)
        samples = self._audio[start : min(before, stretch.end + pad)]

        def again() -> None:
            text, words = self._recognise(samples, start)
            if text.strip():
                stretch.texts, stretch.words = [text], words

        self._joining.append(self._again.submit(again))

    def _decode(self, samples: Any) -> Any:
        r = self._recognizer
        stream = r.create_stream(hotwords=self._hotwords) if self._hotwords else r.create_stream()
        stream.accept_waveform(RATE, samples)
        r.decode_stream(stream)
        return stream.result

    def _recognise(self, samples: Any, start: int) -> tuple[str, list[Word]]:
        result = self._decode(samples)
        words = words_of(
            list(result.tokens), list(result.timestamps), list(result.ys_log_probs), start / RATE
        )
        if words:
            words[-1] = replace(words[-1], cut=True)
        return str(result.text), words
