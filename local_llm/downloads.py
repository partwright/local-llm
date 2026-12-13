"""Model downloads in the background, one task a model, with progress the API can report."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypedDict

import httpx

from .hub import Hub, HubError
from .registry import ModelEntry, Registry

log = logging.getLogger(__name__)


class State(StrEnum):
    DOWNLOADING = "downloading"
    READY = "ready"
    FAILED = "failed"


class Progress(TypedDict):
    state: str
    done_bytes: int
    total_bytes: int
    error: str | None


@dataclass
class _Job:
    task: asyncio.Task[None] | None
    total: int
    done: dict[str, int]
    state: State = State.DOWNLOADING
    error: str | None = None


class Downloads:
    def __init__(self, hub: Hub, registry: Registry, models_root: Path) -> None:
        self._hub = hub
        self._registry = registry
        self._root = models_root
        self._jobs: dict[str, _Job] = {}

    def start(self, entry: ModelEntry) -> None:
        job = _Job(task=None, total=sum(f.bytes for f in entry.files), done={})
        self._jobs[entry.name] = job
        job.task = asyncio.create_task(self._run(entry, job))

    async def _run(self, entry: ModelEntry, job: _Job) -> None:
        try:
            for f in entry.files:

                def progress(n: int, path: str = f.path) -> None:
                    job.done[path] = n

                await self._hub.fetch(
                    entry.repo, entry.revision, f, entry.folder(self._root) / f.path, progress
                )
            await self._registry.mark_ready(entry.name)
            job.state = State.READY
            log.info("model %s ready", entry.name)
        except (HubError, httpx.HTTPError, OSError) as e:
            job.state, job.error = State.FAILED, str(e)
            log.error("model %s download failed: %s", entry.name, e)

    def progress(self, entry: ModelEntry) -> Progress:
        job = self._jobs.get(entry.name)
        total = sum(f.bytes for f in entry.files)
        if job is None:  # downloaded in an earlier run; unfinished ones restart at startup
            state = State.READY if entry.ready else State.DOWNLOADING
            done = total if entry.ready else 0
            return Progress(state=state, done_bytes=done, total_bytes=total, error=None)
        return Progress(
            state=job.state, done_bytes=sum(job.done.values()), total_bytes=total, error=job.error
        )

    def busy(self, name: str) -> bool:
        job = self._jobs.get(name)
        return job is not None and job.state is State.DOWNLOADING

    async def cancel(self, name: str) -> None:
        job = self._jobs.pop(name, None)
        if job and job.task and not job.task.done():
            job.task.cancel()
            await asyncio.gather(job.task, return_exceptions=True)
