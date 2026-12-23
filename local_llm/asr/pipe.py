"""A recogniser in a helper process, as coderote runs tinyasr: the GPL model stays in a program
the server talks to rather than code it links. One process an utterance, on tinyasr-pipe's
protocol: `ready` once loaded, then a frame in (a little-endian u32 count and that many f32
samples) and a line out, the whole text so far; a count of 0 ends the audio."""

from __future__ import annotations

import json
import logging
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from .merge import text_words
from .models import ModelFiles
from .protocols import Samples, Word

log = logging.getLogger(__name__)
READY = "ready"
WORDS = "words"  # the helper's last argument: a JSON line of words after the end's text
# A relative `command` lies here: the repository in development, Resources/app in the bundle.
APP = Path(__file__).resolve().parents[2]
EXIT_WAIT_S = 2.0
COUNT = struct.Struct("<I")
MODEL_SUFFIX = ".tzf.gz"  # upstream names a language group's file by its codes: en-ru-uk.tzf.gz


class PipeError(RuntimeError):
    pass


class Pipe:
    """argv: `command`, the model's files in their pinned order, `languages` comma-joined,
    `start`, `threads`, and the argument asking for words while a client wants their times or
    chances (tinyasr-pipe's ASR VAD LANGS START THREADS [words]); a helper built before it takes
    five. A relative `command` with a slash lies under the app folder; a bare name is looked up
    on PATH."""

    def __init__(
        self,
        model: ModelFiles,
        command: str = "",
        languages: list[str] | tuple[str, ...] = (),
        start: str = "",
        threads: int = 2,
    ) -> None:
        self.model = model
        self.command = command
        self._languages = tuple(languages)
        self.start_language = start
        self.threads = threads
        self.words = True

    def want(self, timestamps: bool, probabilities: bool) -> None:
        """Neither wanted: the helper is not asked for its words line, nor this one to parse it."""
        self.words = timestamps or probabilities

    def argv(self) -> list[str]:
        if not self.command:
            raise PipeError("pipe recogniser: no `command` set for its helper")
        command = self.command
        if "/" in command and not Path(command).is_absolute():
            command = str(APP / command)
        found = shutil.which(command)
        if found is None:
            raise PipeError(f"pipe recogniser: no helper at {self.command}")
        paths = [str(p) for p in self.model.paths()]
        tail = [WORDS] if self.words else []
        langs = ",".join(self._languages)
        return [found, *paths, langs, self.start_language, str(self.threads), *tail]

    def languages(self) -> tuple[str, ...]:
        """The start language first, then the rest it picks among."""
        start = self.start_language or (self._languages[0] if self._languages else "")
        rest = tuple(c for c in self._languages if c != start)
        return (start, *rest) if start else rest

    def known_languages(self) -> tuple[str, ...]:
        """The model's codes, from its file's name; tinyasr takes every one for an unknown code."""
        name = self.model.files[0].name
        return (
            tuple(name.removesuffix(MODEL_SUFFIX).split("-")) if name.endswith(MODEL_SUFFIX) else ()
        )

    def set_languages(self, codes: tuple[str, ...]) -> None:
        """The next utterance starts in the first and picks among all; one fixes the language."""
        known = self.known_languages()
        unknown = [c for c in codes if c not in known]
        if not codes or unknown:
            raise ValueError(f"languages {list(codes)}: one or more of {list(known)}")
        self._languages, self.start_language = codes, codes[0]

    def start(self, words: tuple[str, ...] = ()) -> Piped:
        """The helper loads its model while frames queue; `words` it cannot use."""
        self.model.require()
        # stderr is read only once the helper ends: it writes there only to fail
        proc = subprocess.Popen(
            self.argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        piped = Piped(proc, self.words)
        try:
            first = piped.line()
        except PipeError:
            piped.close()
            raise
        if first != READY:
            piped.close()
            raise PipeError(f"helper said {first!r}, not {READY!r}")
        return piped

    def close(self) -> None:
        """Nothing held between utterances: each helper exits with its own."""


class Piped:
    def __init__(self, proc: subprocess.Popen[bytes], words: bool) -> None:
        self._proc = proc
        self._want_words = words
        self._last = ""
        self._words: tuple[Word, ...] = ()

    def accept(self, samples: Samples) -> str:
        if not samples:
            return self._last
        self._send(samples)
        self._last = self.line()
        return self._last

    def finish(self) -> str:
        self._send(Samples("f"))
        self._last = self.line()
        if not self._want_words:
            return self._last
        try:
            listed = json.loads(self.line())
        except ValueError as e:
            raise PipeError(f"helper's words line is not JSON: {e}") from e
        self._words = tuple(Word(w["text"], w["start"], w["end"], w["logp"]) for w in listed)
        return self._last

    def words(self) -> tuple[Word, ...]:
        """Without the helper's line, the text's words, untimed: enough for the merge's keys."""
        return self._words if self._want_words else tuple(text_words(self._last))

    def close(self) -> None:
        # the helper exits at the end of its input; a closed pipe is that end
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass  # already broken: the helper exited first
        try:
            self._proc.wait(EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            log.warning("speech helper %d did not exit; killed", self._proc.pid)
            self._proc.kill()
            self._proc.wait()

    def _send(self, samples: Samples) -> None:
        if sys.byteorder != "little":
            samples = Samples("f", samples)
            samples.byteswap()
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(COUNT.pack(len(samples)) + samples.tobytes())
            self._proc.stdin.flush()
        except OSError as e:
            raise PipeError(self._failure()) from e

    def line(self) -> str:
        assert self._proc.stdout is not None
        raw = self._proc.stdout.readline()
        if not raw:
            raise PipeError(self._failure())
        return raw.decode("utf-8", "replace").rstrip("\n")

    def _failure(self) -> str:
        """The helper's reason: its stderr and exit code."""
        try:
            code = self._proc.wait(EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            code = self._proc.wait()
        reason = (
            self._proc.stderr.read().decode("utf-8", "replace").strip() if self._proc.stderr else ""
        )
        return reason or f"speech helper ended ({code})"
