"""Speech on the server: named recognisers built from `[asr.recognisers.<name>]`, each loaded by
the first utterance and released after `idle_unload_seconds` without one unless it is kept
(`PUT /admin/recognisers/<name>/keep`, kept.py), which word fields each hands the client, and
the postprocess list every text passes through in order."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypedDict

import httpx

from ..downloads import Progress
from ..hub import Hub
from ..kept import Kept
from ..kept import Kind as KeptKind
from ..plugins import Kind, Plugins, build_list, build_named
from . import adapter as adapters
from .adapter import Adapted, AdapterState
from .merge import Shown
from .models import FOLDER as MODELS_FOLDER
from .models import Downloads, ModelFiles, Pins
from .protocols import Detailed, Fixed, Lingual, Postprocess, Recogniser, Span, Utterance

log = logging.getLogger(__name__)
KEYS = {
    "models",
    "idle_unload_seconds",
    "default",
    "favour_list",
    "recognisers",
    "postprocess",
    "github_token_command",
}
# A recogniser table's keys read here, not by its constructor: the word fields a client gets.
TIMESTAMPS, PROBABILITIES = "timestamps", "probabilities"
ADAPTER = "adapter"  # becomes part of `model`
SHOWN = (TIMESTAMPS, PROBABILITIES)


class SpeechError(ValueError):
    pass


class UnknownRecogniser(SpeechError):
    pass


class Busy(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    """[asr] in config.toml."""

    models: Path | None = None
    idle_unload_s: float = 30.0
    default: str = ""
    favour_list: bool = True
    recognisers: dict[str, dict[str, Any]] = field(default_factory=dict)
    postprocess: list[dict[str, Any]] = field(default_factory=list)
    github_token_command: tuple[str, ...] = ()

    @staticmethod
    def from_table(table: dict[str, Any], base: Path) -> Settings:
        unknown = table.keys() - KEYS
        if unknown:
            raise SpeechError(f"[asr]: unknown {sorted(unknown)}")
        command = table.get("github_token_command", [])
        if not isinstance(command, list) or not all(isinstance(c, str) for c in command):
            raise SpeechError("[asr] github_token_command: a list of strings")
        models = table.get("models") or None
        return Settings(
            models=models and base / models,  # an absolute path stays as it is
            idle_unload_s=float(table.get("idle_unload_seconds", Settings.idle_unload_s)),
            default=table.get("default", ""),
            favour_list=bool(table.get("favour_list", Settings.favour_list)),
            recognisers=dict(table.get("recognisers", {})),
            postprocess=list(table.get("postprocess", [])),
            github_token_command=tuple(command),
        )


class RecogniserState(TypedDict):
    name: str
    model: str | None  # None: built in code, its files its own business
    downloaded: bool | None
    loaded: bool
    # Loaded once its model is here and never released for being idle.
    kept: bool
    # The start language first; None: the recogniser has no language choice.
    languages: list[str] | None
    known_languages: list[str] | None
    # Each word's start and end, and its log-probability, in what `done` hands the client.
    timestamps: bool
    probabilities: bool
    utterances: int
    total_bytes: int
    bytes_on_disk: int
    download: Progress | None
    adapter: AdapterState | None  # None: a plain model


@dataclass
class _Held:
    recogniser: Recogniser
    model: ModelFiles | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    loaded: bool = False
    kept: bool = False
    shown: Shown = field(default_factory=Shown)
    utterances: int = 0
    stale: bool = False  # a new adapter came while this one was in use
    release: asyncio.Task[None] | None = None


def chain(steps: list[Postprocess], text: str) -> Fixed:
    """Every step over the last one's text; an earlier span moves with the text before it and
    goes when a later step replaces its stretch."""
    spans: list[Span] = []
    for step in steps:
        fixed = step.apply(text)
        moved = []
        for old in spans:
            shift, kept = 0, True
            for new in fixed.spans:
                start = new.start - shift  # where it began in the text before this step
                end = start + len(new.heard)
                if end <= old.start:
                    shift += (new.end - new.start) - len(new.heard)
                elif start < old.end:
                    kept = False
            if kept:
                moved.append(Span(old.start + shift, old.end + shift, old.heard, old.sound))
        spans = sorted([*moved, *fixed.spans], key=lambda s: s.start)
        text = fixed.text
    return Fixed(text, tuple(spans))


def _under(state: Path, table: dict[str, Any]) -> dict[str, Any]:
    """A postprocess's relative `path` lies in the state directory, beside the rest of its
    state, so a deploy that replaces the app keeps the owner's file."""
    path = table.get("path")
    if not isinstance(path, str) or not path:
        return table
    return {**table, "path": str(state / Path(path).expanduser())}


def _shown(name: str, table: dict[str, Any]) -> Shown:
    for key in SHOWN:
        if not isinstance(table.get(key, True), bool):
            raise SpeechError(f"[asr.recognisers.{name}] {key}: true or false")
    return Shown(table.get(TIMESTAMPS, True), table.get(PROBABILITIES, True))


def _tell(held: _Held) -> None:
    """A recogniser that can skip work for unwanted fields hears which are wanted."""
    if isinstance(held.recogniser, Detailed):
        held.recogniser.want(held.shown.timestamps, held.shown.probabilities)


class Speech:
    def __init__(
        self,
        settings: Settings,
        state: Path,
        plugins: Plugins | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        kept: Kept | None = None,
    ) -> None:
        """Raises when a table names no recogniser that loads or an option it does not take;
        a model not downloaded fails only its own utterances. `transport` stands in for the
        model hosts in tests; downloads reach only the pins file's hosts, Silero's GitHub among
        them, which the GGUF hub never needs."""
        plugins = plugins or Plugins()
        self.settings = settings
        self._pins = Pins.load(settings.models) if settings.models else Pins((), {})
        self._root = state / MODELS_FOLDER
        self._hub = Hub(transport, self._pins.hosts)
        self.downloads = Downloads(self._hub)
        self._adapters = Hub(transport, adapters.HOSTS)
        context = {"state": state}
        tables = {n: self._with_model(n, t) for n, t in settings.recognisers.items()}
        shown = {n: _shown(n, t) for n, t in tables.items()}
        options = {n: {k: v for k, v in t.items() if k not in SHOWN} for n, t in tables.items()}
        built = build_named(Kind.RECOGNISER, options, "asr.recognisers", context)
        self._held = {
            name: _Held(r, tables[name].get("model"), shown=shown[name])
            for name, r in built.items()
        }
        for name, recogniser in (plugins.recognisers or {}).items():
            # from code: wins over config's, whose word fields still apply
            self._held[name] = _Held(recogniser, None, shown=shown.get(name, Shown()))
        if plugins.postprocess is not None:
            self.postprocess = list(plugins.postprocess)
        else:
            steps = [_under(state, t) for t in settings.postprocess]
            self.postprocess = build_list(Kind.POSTPROCESS, steps, "[asr] postprocess", context)
        if settings.default and settings.default not in self._held:
            raise SpeechError(f"[asr] default = {settings.default!r}: no such recogniser")
        self._kept = kept or Kept(state)
        for name, held in self._held.items():
            held.kept = self._kept.get(KeptKind.RECOGNISER, name, False)
            chosen = self._kept.languages(name)
            if chosen and isinstance(held.recogniser, Lingual):
                try:
                    held.recogniser.set_languages(chosen)
                except ValueError as e:
                    log.warning("recogniser %s keeps the config's languages: %s", name, e)
            fields = {k: v for k, v in self._kept.words(name).items() if k in SHOWN}
            held.shown = replace(held.shown, **fields)
            _tell(held)

    def set_words(
        self, name: str, timestamps: bool | None, probabilities: bool | None
    ) -> RecogniserState:
        """Which word fields the client gets from the next utterance; None leaves one as it is;
        the choice outlives a restart."""
        held = self.held(name)
        if timestamps is None and probabilities is None:
            raise SpeechError(f"set {TIMESTAMPS} or {PROBABILITIES}")
        held.shown = Shown(
            held.shown.timestamps if timestamps is None else timestamps,
            held.shown.probabilities if probabilities is None else probabilities,
        )
        _tell(held)
        fields = {TIMESTAMPS: held.shown.timestamps, PROBABILITIES: held.shown.probabilities}
        self._kept.set_words(name, fields)
        return self.state(name)

    def set_languages(self, name: str, codes: tuple[str, ...]) -> RecogniserState:
        """From the next utterance on; the choice outlives a restart."""
        recogniser = self.held(name).recogniser
        if not isinstance(recogniser, Lingual):
            raise SpeechError(f"recogniser {name!r} has no language choice")
        try:
            recogniser.set_languages(codes)
        except ValueError as e:
            raise SpeechError(str(e)) from e
        self._kept.set_languages(name, codes)
        return self.state(name)

    async def keep(self, name: str, kept: bool) -> RecogniserState:
        """Keeps the recogniser loaded from now on, loading it if its model is here, or lets it
        go after the usual idle time; the choice outlives a restart."""
        held = self.held(name)
        held.kept = kept
        self._kept.set(KeptKind.RECOGNISER, name, kept)
        if kept:
            await self._load(name, held)
        else:
            async with held.lock:
                if held.loaded and not held.utterances and not held.release:
                    held.release = asyncio.create_task(self._release(held))
        return self.state(name)

    async def load_kept(self) -> None:
        """Every kept recogniser whose model is here, loaded; a failure only logged."""
        for name, held in self._held.items():
            if held.kept:
                await self._load(name, held)

    async def _load(self, name: str, held: _Held) -> None:
        async with held.lock:
            if held.loaded or (held.model and held.model.missing()):
                return
            try:
                utterance = await asyncio.to_thread(held.recogniser.start, self.favoured())
                await asyncio.to_thread(utterance.close)
            except Exception:
                log.exception("recogniser %s could not be loaded to keep", name)
                return
            held.loaded = True
            log.info("recogniser %s loaded to keep", name)

    def favoured(self, words: tuple[str, ...] = ()) -> tuple[str, ...]:
        """A stream's words, then what the replacement list writes: a term worth correcting is one
        worth hearing right."""
        from .wordfix import WordFix

        if not self.settings.favour_list:
            return words
        lists = [p.spellings() for p in self.postprocess if isinstance(p, WordFix)]
        return tuple(dict.fromkeys([*words, *(w for spellings in lists for w in spellings)]))

    def replacements(self) -> Path | None:
        """The owner's replacement list: the first wordfix's file, if one has a file."""
        from .wordfix import WordFix

        return next((p.path for p in self.postprocess if isinstance(p, WordFix) and p.path), None)

    def _with_model(self, name: str, table: dict[str, Any]) -> dict[str, Any]:
        """`model`, a name in the pins file, becomes its files; a recogniser without one keeps
        its own."""
        if "model" not in table:
            if ADAPTER in table:
                raise SpeechError(f"[asr.recognisers.{name}] adapter needs a model")
            return table
        if not isinstance(table["model"], str):
            raise SpeechError(f"[asr.recognisers.{name}] model: a name in the speech models file")
        model = self._pins.files(table["model"], self._root)
        if ADAPTER in table:
            model = adapters.adapted(name, table, model, self._root)
        return {**{k: v for k, v in table.items() if k != ADAPTER}, "model": model}

    def names(self) -> list[str]:
        return list(self._held)

    def held(self, name: str | None) -> _Held:
        name = name or self.settings.default
        if name not in self._held:
            known = ", ".join(self._held) or "none configured"
            raise UnknownRecogniser(f"no recogniser {name!r}; known: {known}")
        return self._held[name]

    async def open(self, name: str | None, words: tuple[str, ...] = ()) -> Utterance:
        """An utterance on the recogniser, loading it first if it is down."""
        held = self.held(name)
        async with held.lock:
            if held.release:
                held.release.cancel()
                held.release = None
            if held.model:
                held.model.require()
            favoured = self.favoured(words)
            utterance = await asyncio.to_thread(held.recogniser.start, favoured)
            held.loaded = True
            held.utterances += 1
            return utterance

    async def done(self, name: str | None, utterance: Utterance) -> None:
        held = self.held(name)
        try:
            await asyncio.to_thread(utterance.close)
        finally:
            async with held.lock:
                held.utterances -= 1
                if not held.utterances:
                    await self._drop_stale(held)
                if not held.utterances and held.loaded and not held.kept:
                    held.release = asyncio.create_task(self._release(held))

    async def _release(self, held: _Held) -> None:
        await asyncio.sleep(self.settings.idle_unload_s)
        async with held.lock:
            if held.utterances or not held.loaded or held.kept:
                return
            await asyncio.to_thread(held.recogniser.close)
            held.loaded, held.release = False, None
            log.info("recogniser released after %.0f s idle", self.settings.idle_unload_s)

    def fix(self, text: str) -> Fixed:
        return chain(self.postprocess, text)

    def state(self, name: str) -> RecogniserState:
        held = self.held(name)
        model = held.model
        rec = held.recogniser
        return RecogniserState(
            name=name,
            model=model.id if model else None,
            downloaded=not model.missing() if model else None,
            loaded=held.loaded,
            kept=held.kept,
            languages=list(rec.languages()) if isinstance(rec, Lingual) else None,
            known_languages=list(rec.known_languages()) if isinstance(rec, Lingual) else None,
            timestamps=held.shown.timestamps,
            probabilities=held.shown.probabilities,
            utterances=held.utterances,
            total_bytes=model.total if model else 0,
            bytes_on_disk=model.bytes_on_disk() if model else 0,
            download=self.downloads.progress(model) if model else None,
            adapter=model.state() if isinstance(model, Adapted) else None,
        )

    def download(self, name: str, github_token: str = "") -> RecogniserState:
        """An adapted recogniser's download takes its adapter's latest round every time.
        `github_token` reads the adapter's repository, this once; without it, the configured
        command's does."""
        model = self._model_of(name)
        if not isinstance(model, Adapted):
            self.downloads.start(model)
            return self.state(name)

        async def build() -> None:
            command = self.settings.github_token_command
            token = github_token or await asyncio.to_thread(adapters.token_from, command)
            await model.build(self._adapters, token)
            await self._refresh(name)

        self.downloads.start(model, build)
        return self.state(name)

    async def _refresh(self, name: str) -> None:
        """The next utterance runs on the new files; one in progress ends on the old."""
        held = self.held(name)
        async with held.lock:
            held.stale = held.loaded
            if not held.utterances:
                await self._drop_stale(held)
        if held.kept:
            await self._load(name, held)

    async def _drop_stale(self, held: _Held) -> None:
        """Under the lock, with no utterance open."""
        if held.stale:
            await asyncio.to_thread(held.recogniser.close)
            held.loaded = held.stale = False

    async def remove(self, name: str) -> int:
        """Deletes the recogniser's model files, releasing it first; Busy while in use."""
        model = self._model_of(name)
        users = [h for h in self._held.values() if h.model and h.model.id == model.id]
        for held in users:
            async with held.lock:
                if held.utterances:
                    raise Busy(f"model {model.id} is in use")
                if held.loaded:
                    await asyncio.to_thread(held.recogniser.close)
                    held.loaded = False
        return await self.downloads.remove(model)

    def _model_of(self, name: str) -> ModelFiles:
        held = self.held(name)
        if held.model is None:
            raise SpeechError(f"recogniser {name!r} came from code; its files are its own")
        return held.model

    async def aclose(self) -> None:
        await self._hub.aclose()
        await self._adapters.aclose()
        for held in self._held.values():
            if held.release:
                held.release.cancel()
            if held.loaded:
                await asyncio.to_thread(held.recogniser.close)
                held.loaded = False
