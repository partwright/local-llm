"""The two readers on onnxruntime, OCR for pictures and NER for names in a text: each model pinned in
the `[reading] models` file, downloaded into the state's `reading/<model>/`, loaded by its first
request and released `idle_unload_seconds` after its last. The `reading` extra (onnxruntime,
numpy, Pillow) is imported only at a load, so a site without it serves everything else."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import httpx

from ..asr.models import Downloads, ModelFiles, Pins
from ..downloads import Progress
from ..hub import Hub

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from . import ner, ocr

log = logging.getLogger(__name__)
FOLDER = "reading"  # in the state directory
KEYS = {"models", "idle_unload_seconds", "threads", "ocr", "ner", "window_tokens", "overlap_tokens"}
# Facts of the pinned models' files.
DETECTOR, READER, ALPHABET = "det.onnx", "rec.onnx", "rec.yml"
ENCODER, TOKENIZER, LABELS = "model.fp16.onnx", "tokenizer.json", "config.json"
MODEL_TOKENS = 512  # BERT's positions, [CLS] and [SEP] among them
MARKERS = 2  # [CLS] and [SEP] around every window
ERROR_ONLY = 3  # onnxruntime's log severity: errors and fatal


class Name(StrEnum):
    OCR = "ocr"
    NER = "ner"


class ReadingError(ValueError):
    pass


class UnknownReader(ReadingError):
    pass


class PictureError(ValueError):
    """Not a picture Pillow can decode."""


class Busy(RuntimeError):
    pass


class Model(Protocol):
    """One loaded ONNX model: `inputs` its input names, `run` the first output."""

    inputs: list[str]

    def run(self, feeds: dict[str, NDArray[Any]]) -> NDArray[np.float32]: ...


OpenModel = Callable[[Path, int], Model]


class OnnxModel:
    def __init__(self, path: Path, threads: int) -> None:
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]  # the reading extra

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Paddle's exports carry unused initialisers, one warning each at every load.
        options.log_severity_level = ERROR_ONLY
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self._session.get_inputs()]
        self._output = self._session.get_outputs()[0].name

    def run(self, feeds: dict[str, NDArray[Any]]) -> NDArray[np.float32]:
        import numpy as np

        return np.asarray(self._session.run([self._output], feeds)[0], np.float32)


@dataclass(frozen=True)
class Settings:
    """[reading] in config.toml."""

    models: Path | None = None
    idle_unload_s: float = 30.0
    threads: int = 4
    ocr: str = ""
    ner: str = ""
    window_tokens: int = MODEL_TOKENS - 2
    overlap_tokens: int = 128

    @staticmethod
    def from_table(table: dict[str, Any], base: Path) -> Settings:
        unknown = table.keys() - KEYS
        if unknown:
            raise ReadingError(f"[reading]: unknown {sorted(unknown)}")
        models = table.get("models") or None
        settings = Settings(
            models=models and base / models,
            idle_unload_s=float(table.get("idle_unload_seconds", Settings.idle_unload_s)),
            threads=int(table.get("threads", Settings.threads)),
            ocr=table.get("ocr", ""),
            ner=table.get("ner", ""),
            window_tokens=int(table.get("window_tokens", Settings.window_tokens)),
            overlap_tokens=int(table.get("overlap_tokens", Settings.overlap_tokens)),
        )
        if not 0 < settings.window_tokens <= MODEL_TOKENS - MARKERS:
            raise ReadingError(f"[reading] window_tokens: 1 to {MODEL_TOKENS - MARKERS}")
        if not 0 <= settings.overlap_tokens < settings.window_tokens:
            raise ReadingError("[reading] overlap_tokens: at least 0, below window_tokens")
        return settings


class ReaderState(TypedDict):
    name: str
    model: str
    downloaded: bool
    loaded: bool
    requests: int  # in flight
    total_bytes: int
    bytes_on_disk: int
    download: Progress | None


@dataclass
class _Ocr:
    detector: Model
    reader: Model
    chars: list[str]


@dataclass
class _Ner:
    encoder: Model
    tokenizer: ner.WordPiece
    labels: list[str]


@dataclass
class _Held:
    model: ModelFiles
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    loaded: _Ocr | _Ner | None = None
    requests: int = 0
    release: asyncio.Task[None] | None = None


class Readers:
    def __init__(
        self,
        settings: Settings,
        state: Path,
        transport: httpx.AsyncBaseTransport | None = None,
        open_model: OpenModel | None = None,
    ) -> None:
        """Raises when `ocr` or `ner` names a model the pins file lacks; a reader left empty is
        not served. `open_model` stands in for onnxruntime in tests, `transport` for the hosts."""
        self.settings = settings
        self._pins = Pins.load(settings.models) if settings.models else Pins((), {})
        self._hub = Hub(transport, self._pins.hosts)
        self.downloads = Downloads(self._hub)
        self._open: OpenModel = open_model or OnnxModel
        root = state / FOLDER
        self._held: dict[Name, _Held] = {}
        for name, model in ((Name.OCR, settings.ocr), (Name.NER, settings.ner)):
            if model:
                try:
                    self._held[name] = _Held(self._pins.files(model, root))
                except ValueError as e:
                    raise ReadingError(f"[reading] {name}: {e}") from e

    def held(self, name: str) -> _Held:
        if name not in self._held:
            known = ", ".join(self._held) or "none configured"
            raise UnknownReader(f"no reader {name!r}; known: {known}")
        return self._held[Name(name)]

    def names(self) -> list[str]:
        return list(self._held)

    def _load(self, name: Name, model: ModelFiles) -> _Ocr | _Ner:
        from . import ner, ocr  # the reading extra: an ImportError here is the 503 routes give

        threads = self.settings.threads
        if name is Name.OCR:
            chars = ocr.alphabet(model.path(ALPHABET))
            return _Ocr(
                self._open(model.path(DETECTOR), threads),
                self._open(model.path(READER), threads),
                chars,
            )
        return _Ner(
            self._open(model.path(ENCODER), threads),
            ner.WordPiece.load(model.path(TOKENIZER)),
            ner.labels(model.path(LABELS)),
        )

    async def _use(self, name: Name) -> tuple[_Held, _Ocr | _Ner]:
        """The reader loaded, its lock held: one request at a time a reader, since each run
        already takes `threads` cores."""
        held = self.held(name)
        await held.lock.acquire()
        try:
            if held.release:
                held.release.cancel()
                held.release = None
            held.model.require()
            if held.loaded is None:
                held.loaded = await asyncio.to_thread(self._load, name, held.model)
                log.info("reader %s loaded %s", name, held.model.id)
            held.requests += 1
            return held, held.loaded
        except BaseException:
            held.lock.release()
            raise

    def _done(self, held: _Held) -> None:
        held.requests -= 1
        if not held.requests and held.loaded is not None:
            held.release = asyncio.create_task(self._release(held))
        held.lock.release()

    async def _release(self, held: _Held) -> None:
        await asyncio.sleep(self.settings.idle_unload_s)
        async with held.lock:
            if held.requests or held.loaded is None:
                return
            held.loaded, held.release = None, None
            log.info(
                "reader %s released after %.0f s idle", held.model.id, self.settings.idle_unload_s
            )

    async def read(self, picture: bytes) -> ocr.Read:
        from . import ocr

        held, loaded = await self._use(Name.OCR)
        try:
            assert isinstance(loaded, _Ocr)
            det, rec = loaded.detector, loaded.reader

            def detector(x: NDArray[np.float32]) -> NDArray[np.float32]:
                return det.run({det.inputs[0]: x})

            def reader(x: NDArray[np.float32]) -> NDArray[np.float32]:
                return rec.run({rec.inputs[0]: x})

            return await asyncio.to_thread(ocr.read, picture, detector, reader, loaded.chars)
        finally:
            self._done(held)

    async def find(self, text: str, skip: list[tuple[int, int]]) -> ner.Found:
        held, loaded = await self._use(Name.NER)
        import numpy as np

        from . import ner

        try:
            assert isinstance(loaded, _Ner)
            model = loaded.encoder

            def encode(ids: NDArray[np.int64]) -> NDArray[np.float32]:
                feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
                if "token_type_ids" in model.inputs:
                    feeds["token_type_ids"] = np.zeros_like(ids)
                return model.run(feeds)

            s = self.settings
            return await asyncio.to_thread(
                ner.find, text, encode, loaded.tokenizer, loaded.labels,
                s.window_tokens, s.overlap_tokens, skip,
            )  # fmt: skip
        finally:
            self._done(held)

    def state(self, name: str) -> ReaderState:
        held = self.held(name)
        model = held.model
        return ReaderState(
            name=name,
            model=model.id,
            downloaded=not model.missing(),
            loaded=held.loaded is not None,
            requests=held.requests,
            total_bytes=model.total,
            bytes_on_disk=model.bytes_on_disk(),
            download=self.downloads.progress(model),
        )

    def download(self, name: str) -> ReaderState:
        self.downloads.start(self.held(name).model)
        return self.state(name)

    async def remove(self, name: str) -> int:
        """Deletes the reader's model files, releasing it first; Busy while it reads."""
        held = self.held(name)
        if held.requests or held.lock.locked():
            raise Busy(f"reader {name} is in use")
        async with held.lock:
            if held.release:
                held.release.cancel()
            held.loaded, held.release = None, None
        return await self.downloads.remove(held.model)

    async def aclose(self) -> None:
        await self._hub.aclose()
        for held in self._held.values():
            if held.release:
                held.release.cancel()
            held.loaded = None
