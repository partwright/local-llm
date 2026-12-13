"""The weight files on disk."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

WEIGHT_SUFFIXES = (".gguf", ".gguf_file")


class WeightFile(TypedDict):
    path: str  # relative to the models folder
    bytes: int
    loaded: bool  # the running llama-server maps it


def list_weights(root: Path, in_use: set[Path]) -> list[WeightFile]:
    return [
        WeightFile(
            path=str(f.relative_to(root)), bytes=f.stat().st_size, loaded=f.resolve() in in_use
        )
        for f in sorted(root.rglob("*"))
        if f.is_file() and f.name.endswith(WEIGHT_SUFFIXES)
    ]
