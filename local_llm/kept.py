"""Choices made through the admin API over the config's defaults: which chat models and recognisers
stay loaded, each recogniser's languages and the word fields it hands clients; kept in the state directory, so a restart or a deploy
keeps them."""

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


LANGUAGES = "languages"  # recogniser name -> its codes, the start one first
WORDS = "words"  # recogniser name -> {"timestamps": bool, "probabilities": bool}


class Kept:
    def __init__(self, state: Path) -> None:
        self._path = state / FILE
        self._choices: dict[str, dict[str, bool]] = {k.value: {} for k in Kind}
        self._languages: dict[str, list[str]] = {}
        self._words: dict[str, dict[str, bool]] = {}
        try:
            raw = json.loads(self._path.read_text())
        except FileNotFoundError:
            return
        except ValueError as e:
            log.error("%s unreadable, the config's defaults apply: %s", self._path, e)
            return
        if not isinstance(raw, dict):
            return
        for kind in Kind:
            table = raw.get(kind.value, {})
            self._choices[kind.value] = {
                n: v for n, v in table.items() if isinstance(n, str) and isinstance(v, bool)
            }
        self._languages = {
            n: v
            for n, v in raw.get(LANGUAGES, {}).items()
            if isinstance(v, list) and v and all(isinstance(c, str) for c in v)
        }
        self._words = {
            n: {k: b for k, b in v.items() if isinstance(b, bool)}
            for n, v in raw.get(WORDS, {}).items()
            if isinstance(v, dict)
        }

    def get(self, kind: Kind, name: str, default: bool) -> bool:
        return self._choices[kind.value].get(name, default)

    def names(self, kind: Kind) -> list[str]:
        """Every name a choice was made for, kept or not."""
        return list(self._choices[kind.value])

    def set(self, kind: Kind, name: str, keep: bool) -> None:
        self._choices[kind.value][name] = keep
        self._save()
        log.info("%s %s %s", kind.value, name, "kept loaded" if keep else "released when idle")

    def languages(self, name: str) -> tuple[str, ...]:
        """A recogniser's languages as last set, or () for the config's."""
        return tuple(self._languages.get(name, ()))

    def set_languages(self, name: str, codes: tuple[str, ...]) -> None:
        self._languages[name] = list(codes)
        self._save()
        log.info("recogniser %s languages %s", name, ",".join(codes))

    def words(self, name: str) -> dict[str, bool]:
        """A recogniser's word fields as last set, each on or off; {} for the config's."""
        return dict(self._words.get(name, {}))

    def set_words(self, name: str, fields: dict[str, bool]) -> None:
        self._words[name] = dict(fields)
        self._save()
        log.info("recogniser %s word fields %s", name, fields)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        saved = {**self._choices, LANGUAGES: self._languages, WORDS: self._words}
        self._path.write_text(json.dumps(saved, indent=2))
