"""A speaker's adapter over a pinned speech model: a private GitHub repository holds each one's
card (adapter.toml) and, in LFS, its weights; a download grafts them into a copy of the base
encoder (graft.py). The adapted model's folder is whole by itself, so the plain recogniser of the
same base can be removed and nothing else tells the two apart."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import subprocess
import tomllib
from base64 import b64encode
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from ..hub import Hub, HubError
from ..registry import RemoteFile
from .graft import graft
from .models import ModelError, ModelFiles

log = logging.getLogger(__name__)
API, GITHUB = "https://api.github.com", "https://github.com"
# LFS hands out the file from the last one.
HOSTS = ("api.github.com", "github.com", "github-cloud.githubusercontent.com")
CARD = "adapter.toml"
ENCODER = "encoder.int8.onnx"
LFS = "application/vnd.git-lfs+json"
SOURCE = re.compile(r"([\w.-]+/[\w.-]+)/([\w./-]+?)(?:@([\w./-]+))?")
TOKEN_SECONDS = 10


class AdapterError(ModelError):
    """The adapter does not fit its base, or its card is malformed."""


class AdapterState(TypedDict):
    source: str
    round: int | None  # None: not downloaded
    trained: str | None


@dataclass(frozen=True)
class Source:
    """`owner/repo/folder@ref`; without a ref, the default branch."""

    repo: str
    folder: str
    ref: str = "HEAD"

    @staticmethod
    def parse(text: str) -> Source:
        found = SOURCE.fullmatch(text)
        if not found or ".." in text:
            raise AdapterError(f"adapter {text!r}: owner/repo/folder or owner/repo/folder@ref")
        return Source(found[1], found[2], found[3] or "HEAD")

    def __str__(self) -> str:
        return f"{self.repo}/{self.folder}" + ("" if self.ref == "HEAD" else f"@{self.ref}")


@dataclass(frozen=True)
class Card:
    round: int
    trained: str
    weights: RemoteFile
    base_sha256: str
    scale: float

    @staticmethod
    def parse(text: str) -> Card:
        try:
            raw = tomllib.loads(text)
            f = raw["file"]
            return Card(
                round=int(raw["round"]),
                trained=str(raw["trained"]),
                weights=RemoteFile(str(f["name"]), int(f["bytes"]), str(f["sha256"])),
                base_sha256=str(raw["base"]["encoder_int8_sha256"]),
                scale=float(raw["lora"]["scale"]),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise AdapterError(f"{CARD}: {type(e).__name__} {e}") from e


@dataclass(frozen=True)
class Adapted(ModelFiles):
    """`files` are the base's pins, so `total` counts the base; the encoder here is larger."""

    base: ModelFiles
    source: Source

    def card(self) -> Card | None:
        """The downloaded adapter's; its file is written last, so a card means a whole encoder."""
        try:
            card = Card.parse(self.path(CARD).read_text())
        except FileNotFoundError:
            return None
        except (AdapterError, OSError) as e:
            log.warning("%s: %s", self.path(CARD), e)
            return None
        return card if card.base_sha256 == self._encoder_sha256() else None

    def source_path(self, name: str) -> Path:
        return self.base.path(name)

    def _encoder_sha256(self) -> str:
        return next((f.sha256 for f in self.files if f.name == ENCODER), "")

    def missing(self) -> list[str]:
        lacking = [n for n in super().missing() if n != ENCODER]
        if self.card() is None or not self.path(ENCODER).is_file():
            lacking.append(ENCODER)
        return lacking

    def state(self) -> AdapterState:
        card = self.card()
        return AdapterState(
            source=str(self.source),
            round=card.round if card else None,
            trained=card.trained if card else None,
        )

    async def build(self, hub: Hub, token: str) -> None:
        """The latest adapter over the base, whose files are in place already."""
        card, text, weights = await self._fetch(hub, token)
        if card.base_sha256 != self._encoder_sha256():
            raise AdapterError(f"{self.source} was trained on another encoder than {self.base.id}")
        layers = await asyncio.to_thread(self._assemble, card, text, weights)
        log.info("model %s: round %d grafted into %d layers", self.id, card.round, layers)

    async def _fetch(self, hub: Hub, token: str) -> tuple[Card, str, Path]:
        s = self.source
        bearer = {"Authorization": f"Bearer {token}"} if token else {}
        accept = {"Accept": "application/vnd.github.sha"}
        # The branch's commit first: the card and the weights then come from one round.
        commit = await hub.text(f"{API}/repos/{s.repo}/commits/{s.ref}", bearer | accept)
        accept = {"Accept": "application/vnd.github.raw+json"}
        url = f"{API}/repos/{s.repo}/contents/{s.folder}/{CARD}?ref={commit.strip()}"
        text = await hub.text(url, bearer | accept)
        card = Card.parse(text)
        basic = b64encode(f"x-access-token:{token}".encode()).decode()
        ask = {
            "operation": "download",
            "transfers": ["basic"],
            "objects": [{"oid": card.weights.sha256, "size": card.weights.bytes}],
        }
        headers = {"Accept": LFS, "Content-Type": LFS}
        if token:
            headers["Authorization"] = f"Basic {basic}"
        answer = await hub.ask(f"{GITHUB}/{s.repo}.git/info/lfs/objects/batch", ask, headers)
        try:
            action = answer["objects"][0]["actions"]["download"]
            href, headers = str(action["href"]), dict(action.get("header", {}))
        except (KeyError, IndexError, TypeError) as e:
            raise HubError(f"{s}: its weights are not in the repository's LFS") from e
        weights = self.path(f"{card.weights.sha256}.safetensors")
        await hub.fetch_url(href, card.weights, weights, lambda _: None, headers)
        return card, text, weights

    def _assemble(self, card: Card, text: str, weights: Path) -> int:
        part = self.path(ENCODER + ".part")
        try:
            layers = graft(self.base.path(ENCODER), weights, card.scale, part)
            for f in self.files:
                if f.name != ENCODER:
                    _copy(self.base.path(f.name), self.path(f.name))
            self.path(CARD).unlink(missing_ok=True)
            os.replace(part, self.path(ENCODER))
            self.path(CARD).write_text(text)
        finally:
            part.unlink(missing_ok=True)
            weights.unlink(missing_ok=True)
        return layers


def _copy(source: Path, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    shutil.copyfile(source, part)
    os.replace(part, dest)


def token_from(command: tuple[str, ...]) -> str:
    """The GitHub token a configured command prints; "" without a command."""
    if not command:
        return ""
    try:
        ran = subprocess.run(
            command, capture_output=True, text=True, timeout=TOKEN_SECONDS, check=True
        )
    except (OSError, subprocess.SubprocessError) as e:
        # Its output stays out of the message: it may hold the token.
        raise AdapterError(f"github_token_command {command[0]}: {type(e).__name__}") from e
    return ran.stdout.strip()


def adapted(name: str, table: dict[str, Any], base: ModelFiles, root: Path) -> Adapted:
    """The model of a recogniser whose table names an `adapter`, in a folder of its own."""
    source = table["adapter"]
    if not isinstance(source, str) or ENCODER not in {f.name for f in base.files}:
        raise AdapterError(f"[asr.recognisers.{name}] adapter: a GigaAM model's owner/repo/folder")
    own = f"{base.id}@{name}"
    return Adapted(own, root / own, base.files, base, Source.parse(source))
