"""Pinned models, speech's and the readers': files pinned with size and sha256 in a config file,
downloaded in the background into a folder of the state (`speech/<model>/`, `reading/<model>/`); a
file under its final name is whole, since the hub renames a `.part` only once its sha256
matches."""

from __future__ import annotations

import asyncio
import logging
import shutil
import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from ..downloads import Progress, State
from ..hub import Hub, HubError
from ..registry import RemoteFile

log = logging.getLogger(__name__)
FOLDER = "speech"  # in the state directory
FILE_KEYS = {"name", "bytes", "sha256", "url"}


class ModelError(ValueError):
    """The pins file is malformed, or a recogniser names a model it lacks."""


class NotDownloaded(RuntimeError):
    pass


@dataclass(frozen=True)
class Pinned:
    name: str
    url: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class ModelFiles:
    """One model's files in its folder; what a recogniser's `model` option becomes."""

    id: str
    folder: Path
    files: tuple[Pinned, ...]

    def path(self, name: str) -> Path:
        return self.folder / name

    def source_path(self, name: str) -> Path:
        """Where the pinned file itself is downloaded to."""
        return self.path(name)

    def paths(self) -> list[Path]:
        return [self.path(f.name) for f in self.files]

    def missing(self) -> list[str]:
        return [f.name for f in self.files if not _whole(self.path(f.name), f.bytes)]

    def require(self) -> None:
        """Raises unless every file is in place: a load would fail deep in the library instead."""
        if missing := self.missing():
            raise NotDownloaded(f"model {self.id} not downloaded (lacks {missing[0]})")

    def bytes_on_disk(self) -> int:
        if not self.folder.is_dir():
            return 0
        return sum(p.stat().st_size for p in self.folder.iterdir() if p.is_file())

    @property
    def total(self) -> int:
        return sum(f.bytes for f in self.files)


def _whole(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


@dataclass(frozen=True)
class Pins:
    hosts: tuple[str, ...]
    models: dict[str, tuple[Pinned, ...]]

    @staticmethod
    def load(path: Path) -> Pins:
        """The whole file checked at start, so a typo fails the start, not a download."""
        raw = tomllib.loads(path.read_text())
        models = {}
        for name, table in raw.get("models", {}).items():
            files = []
            for f in table.get("files", []):
                if f.keys() != FILE_KEYS:
                    raise ModelError(
                        f"{path.name} [models.{name}]: a file needs {sorted(FILE_KEYS)}"
                    )
                files.append(Pinned(f["name"], f["url"], f["bytes"], f["sha256"]))
            if not files:
                raise ModelError(f"{path.name} [models.{name}]: no files")
            models[name] = tuple(files)
        return Pins(tuple(raw.get("hosts", ())), models)

    def files(self, model: str, root: Path) -> ModelFiles:
        if model not in self.models:
            raise ModelError(f"no model {model!r}; known: {', '.join(sorted(self.models))}")
        return ModelFiles(model, root / model, self.models[model])


@dataclass
class _Job:
    task: asyncio.Task[None] | None
    done: dict[str, int]
    state: State = State.DOWNLOADING
    error: str | None = None


class Downloads:
    """One background task a model, with progress as the model downloads report it."""

    def __init__(self, hub: Hub) -> None:
        self._hub = hub
        self._jobs: dict[str, _Job] = {}

    def start(self, model: ModelFiles, then: Callable[[], Awaitable[None]] | None = None) -> None:
        """`then` runs once the files are in place, as part of the download: an adapter's build."""
        if self.busy(model.id):
            return
        job = _Job(task=None, done={})
        self._jobs[model.id] = job
        job.task = asyncio.create_task(self._run(model, job, then))

    async def _run(
        self, model: ModelFiles, job: _Job, then: Callable[[], Awaitable[None]] | None
    ) -> None:
        try:
            for f in model.files:

                def progress(n: int, name: str = f.name) -> None:
                    job.done[name] = n

                pin = RemoteFile(f.name, f.bytes, f.sha256)
                await self._hub.fetch_url(f.url, pin, model.source_path(f.name), progress)
            if then:
                await then()
            job.state = State.READY
            log.info("model %s ready", model.id)
        except (HubError, httpx.HTTPError, OSError, ValueError) as e:  # ValueError: a bad adapter
            job.state, job.error = State.FAILED, str(e)
            log.error("model %s download failed: %s", model.id, e)

    def progress(self, model: ModelFiles) -> Progress | None:
        """None when no download ran in this process."""
        job = self._jobs.get(model.id)
        if job is None:
            return None
        return Progress(
            state=job.state,
            done_bytes=sum(job.done.values()),
            total_bytes=model.total,
            error=job.error,
        )

    def busy(self, model: str) -> bool:
        job = self._jobs.get(model)
        return job is not None and job.state is State.DOWNLOADING

    async def remove(self, model: ModelFiles) -> int:
        """Cancels its download and deletes its folder; the bytes freed."""
        job = self._jobs.pop(model.id, None)
        if job and job.task and not job.task.done():
            job.task.cancel()
            await asyncio.gather(job.task, return_exceptions=True)
        freed = model.bytes_on_disk()
        await asyncio.to_thread(shutil.rmtree, model.folder, True)
        log.info("model %s removed, %d bytes", model.id, freed)
        return freed
