"""Which models stay loaded, as set through the admin API: chat models and recognisers by name,
each choice over the config's default and kept in the state directory, so a restart or a deploy
keeps it."""

from __future__ import annotations

import json
import logging
from enum import StrEnum
from pathlib import Path

log = logging.getLogger(__name__)
FILE = "kept.json"


class Kind(StrEnum):
    MODEL = "models"
    RECOGNISER = "recognisers"


class Kept:
    def __init__(self, state: Path) -> None:
        self._path = state / FILE
        self._choices: dict[str, dict[str, bool]] = {k.value: {} for k in Kind}
        try:
            raw = json.loads(self._path.read_text())
        except FileNotFoundError:
            return
        except ValueError as e:
            log.error("%s unreadable, the config's defaults apply: %s", self._path, e)
            return
        for kind in Kind:
            table = raw.get(kind.value, {}) if isinstance(raw, dict) else {}
            self._choices[kind.value] = {
                n: v for n, v in table.items() if isinstance(n, str) and isinstance(v, bool)
            }

    def get(self, kind: Kind, name: str, default: bool) -> bool:
        return self._choices[kind.value].get(name, default)

    def names(self, kind: Kind) -> list[str]:
        """Every name a choice was made for, kept or not."""
        return list(self._choices[kind.value])

    def set(self, kind: Kind, name: str, keep: bool) -> None:
        self._choices[kind.value][name] = keep
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._choices, indent=2))
        log.info("%s %s %s", kind.value, name, "kept loaded" if keep else "released when idle")
