"""Disk use: per model, weight files no model claims, the conversation-state cache; and removal
of a model's files or the cache."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TypedDict

from .registry import ModelEntry

WEIGHT_SUFFIXES = (".gguf", ".gguf_file")


class ModelUsage(TypedDict):
    name: str
    bytes_on_disk: int  # files present, partial downloads included
    shared_bytes: int  # of those, files another model also uses


class FileUsage(TypedDict):
    path: str
    bytes: int


class CacheUsage(TypedDict):
    slot_files: int
    slot_bytes: int
    log_bytes: int


class Usage(TypedDict):
    disk_free_bytes: int
    models: list[ModelUsage]
    untracked: list[FileUsage]  # weight files under the models folder no model claims
    cache: CacheUsage


def _size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def _with_part(p: Path) -> list[Path]:
    return [p, p.with_name(p.name + ".part")]


def _dir_bytes(d: Path) -> tuple[int, int]:
    files = [p for p in d.rglob("*") if p.is_file()] if d.exists() else []
    return len(files), sum(p.stat().st_size for p in files)


class Storage:
    def __init__(self, cache: Path) -> None:
        self.models_root = cache / "models"
        self.slots_dir = cache / "slots"
        self.logs_dir = cache / "logs"

    def usage(self, entries: list[ModelEntry]) -> Usage:
        owners: dict[Path, int] = {}
        for e in entries:
            for p in e.local_paths(self.models_root):
                owners[p] = owners.get(p, 0) + 1
        models = [
            ModelUsage(
                name=e.name,
                bytes_on_disk=sum(
                    _size(q) for p in e.local_paths(self.models_root) for q in _with_part(p)
                ),
                shared_bytes=sum(
                    _size(p) for p in e.local_paths(self.models_root) if owners[p] > 1
                ),
            )
            for e in entries
        ]
        claimed = {q for p in owners for q in _with_part(p)}
        untracked = [
            FileUsage(path=str(p.relative_to(self.models_root)), bytes=p.stat().st_size)
            for p in sorted(self.models_root.rglob("*"))
            if p.is_file() and p.name.endswith((*WEIGHT_SUFFIXES, ".part")) and p not in claimed
        ] if self.models_root.exists() else []  # fmt: skip
        slot_files, slot_bytes = _dir_bytes(self.slots_dir)
        _, log_bytes = _dir_bytes(self.logs_dir)
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        return Usage(
            disk_free_bytes=shutil.disk_usage(self.slots_dir).free,
            models=models,
            untracked=untracked,
            cache=CacheUsage(slot_files=slot_files, slot_bytes=slot_bytes, log_bytes=log_bytes),
        )

    def remove_model_files(self, entry: ModelEntry, others: list[ModelEntry]) -> int:
        """Delete the files only this model uses; returns bytes freed."""
        kept = {p for o in others for p in o.local_paths(self.models_root)}
        freed = 0
        for p in entry.local_paths(self.models_root):
            if p in kept:
                continue
            for q in _with_part(p):
                if q.exists():
                    freed += q.stat().st_size
                    q.unlink()
        folder = entry.folder(self.models_root)
        for d in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
        if folder.exists() and not any(folder.iterdir()):
            folder.rmdir()
        return freed

    def clear_slots(self) -> int:
        """Delete every saved conversation state; returns bytes freed."""
        freed = 0
        for p in self.slots_dir.rglob("*.bin*"):  # states and .prefix files, every model's
            freed += p.stat().st_size
            p.unlink()
        return freed
