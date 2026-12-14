"""The model registry: which models exist, where their files come from, how llama-server runs
them. One JSON file the proxy alone writes, replaced atomically so a crash never leaves half of
it; editing it by hand while the proxy runs loses the edit."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class RemoteFile:
    path: str  # inside the repo
    bytes: int
    sha256: str


@dataclass(frozen=True)
class ModelEntry:
    name: str
    repo: str  # Hugging Face repo id
    revision: str  # the commit the files were pinned to when added
    model: str  # first GGUF file, the one --model gets
    shard: str | None  # a tensor file loaded beside it (--shard), such as Qwen4's engram
    args: list[str] = field(default_factory=list)  # extra llama-server flags: sampling, effort
    files: list[RemoteFile] = field(default_factory=list)
    ready: bool = False  # every file downloaded and sha256-checked
    # client effort -> one the chat template knows; Qwen4's has no `medium`
    effort: dict[str, str] = field(default_factory=dict)

    def folder(self, models_root: Path) -> Path:
        return models_root / self.repo.split("/")[-1]

    def local_paths(self, models_root: Path) -> list[Path]:
        return [self.folder(models_root) / f.path for f in self.files]


class RegistryError(ValueError):
    pass


class Registry:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = asyncio.Lock()
        self._entries: dict[str, ModelEntry] = {}
        if path.exists():
            for raw in json.loads(path.read_text()):
                files = [RemoteFile(**f) for f in raw.pop("files", [])]
                entry = ModelEntry(**raw, files=files)
                self._entries[entry.name] = entry

    def get(self, name: str) -> ModelEntry:
        try:
            return self._entries[name]
        except KeyError:
            raise RegistryError(f"no model {name!r}") from None

    def all(self) -> list[ModelEntry]:
        return sorted(self._entries.values(), key=lambda e: e.name)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(e) for e in self.all()], indent=1))
        os.replace(tmp, self._path)

    async def add(self, entry: ModelEntry) -> None:
        if not NAME.match(entry.name):
            raise RegistryError(f"name {entry.name!r}: lowercase letters, digits, . _ -")
        async with self._lock:
            if entry.name in self._entries:
                raise RegistryError(f"model {entry.name!r} exists")
            self._entries[entry.name] = entry
            self._save()

    async def mark_ready(self, name: str) -> None:
        async with self._lock:
            self._entries[name] = replace(self.get(name), ready=True)
            self._save()

    async def set_effort(self, name: str, effort: dict[str, str]) -> ModelEntry:
        async with self._lock:
            entry = replace(self.get(name), effort=effort)
            self._entries[name] = entry
            self._save()
            return entry

    async def remove(self, name: str) -> ModelEntry:
        async with self._lock:
            entry = self.get(name)
            del self._entries[name]
            self._save()
            return entry
