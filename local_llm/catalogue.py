"""What can be installed: the platform's vetted models, pinned in a config file to a commit and
each file's sha256, and Hugging Face's GGUF search beyond them, whose hit becomes an entry only
when picked, so a search spends no tree read on hits nobody picks."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .hub import Hub
from .registry import NAME, ModelEntry, RemoteFile

GGUF = ".gguf"
# llama.cpp's split naming; --model takes the first part and finds the rest beside it.
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
COMPANIONS = ("mmproj", "mtp")  # a vision encoder or a draft model: never the model itself
TOOLS = "tools"  # a chat template that renders tool definitions names them
VETTED_KEYS = {"repo", "revision", "model", "shard", "projector", "args", "effort", "files"}


class CatalogueError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    """[catalogue] in config.toml; the platform overlay names the vetted file."""

    vetted: Path | None = None
    hosts: tuple[str, ...] = ("huggingface.co", "us.aws.cdn.hf.co")
    quants: tuple[str, ...] = ("Q4_K_M", "Q4_0", "Q4_K_S")
    search_limit: int = 20

    @staticmethod
    def from_table(table: dict[str, Any], base: Path) -> Settings:
        unknown = table.keys() - {"vetted", "hosts", "quants", "search_limit"}
        if unknown:
            raise CatalogueError(f"[catalogue]: unknown {sorted(unknown)}")
        vetted = table.get("vetted") or None
        return Settings(
            vetted=vetted and base / vetted,  # an absolute path stays as it is
            hosts=tuple(table.get("hosts", Settings.hosts)),
            quants=tuple(table.get("quants", Settings.quants)),
            search_limit=table.get("search_limit", Settings.search_limit),
        )


@dataclass(frozen=True)
class Hit:
    """A GGUF repo a search found, before its file is picked: what one search request tells."""

    repo: str
    commit: str
    downloads: int
    params: int | None
    context_max: int | None
    tools: bool
    license: str | None


def split_parts(path: str) -> list[str]:
    """Every part of a split GGUF named by its first part; the path alone when it is whole."""
    m = SPLIT.search(path)
    if m is None:
        return [path]
    if int(m[1]) != 1:
        raise CatalogueError(f"{path}: name the first part, -00001-of-{m[2]}")
    stem = path[: m.start()]
    return [f"{stem}-{i:05d}-of-{m[2]}{GGUF}" for i in range(1, int(m[2]) + 1)]


def name_of(path: str) -> str:
    """The registry name a file suggests: its stem without folder or split suffix, lowercased."""
    stem = SPLIT.sub("", path.rsplit("/", 1)[-1]).removesuffix(GGUF).lower()
    return re.sub(r"[^a-z0-9._-]", "-", stem)[:64]


def pick_file(files: list[RemoteFile], quants: tuple[str, ...]) -> RemoteFile | None:
    """The model file to run: the first quant by preference, at the repo's top, never a companion
    nor a later split part."""
    models = [
        f
        for f in files
        if f.path.endswith(GGUF)
        and "/" not in f.path
        and not f.path.startswith(COMPANIONS)
        and int((SPLIT.search(f.path) or [0, "1"])[1]) == 1
    ]
    return next((f for q in quants for f in models if q in f.path), None)


def hit(raw: dict[str, Any]) -> Hit | None:
    """A search result as a hit; None when it lacks the id or commit a pin needs."""
    if not isinstance(raw.get("id"), str) or not isinstance(raw.get("sha"), str):
        return None
    gguf = raw.get("gguf") or {}
    card = raw.get("cardData") or {}
    template = gguf.get("chat_template")
    return Hit(
        repo=raw["id"],
        commit=raw["sha"],
        downloads=raw.get("downloads") or 0,
        params=gguf.get("total"),
        context_max=gguf.get("context_length"),
        tools=isinstance(template, str) and TOOLS in template,
        license=card.get("license") if isinstance(card.get("license"), str) else None,
    )


def load_vetted(path: Path) -> dict[str, ModelEntry]:
    """The vetted file's [models.<name>] tables as registry entries, checked whole at start: a
    pinned commit, every file the entry names listed with its size and sha256, every split part."""
    raw = tomllib.loads(path.read_text()).get("models", {})
    out = {}
    for name, t in raw.items():
        where = f"{path.name} [models.{name}]"
        unknown = t.keys() - VETTED_KEYS
        if unknown:
            raise CatalogueError(f"{where}: unknown {sorted(unknown)}")
        if not NAME.match(name):
            raise CatalogueError(f"{where}: name: lowercase letters, digits, . _ -")
        if not COMMIT.match(t["revision"]):
            raise CatalogueError(f"{where}: revision must be a full commit, not a branch")
        files = [RemoteFile(f["path"], f["bytes"], f["sha256"]) for f in t["files"]]
        listed = {f.path for f in files}
        named = [*split_parts(t["model"]), *(t.get(k) for k in ("shard", "projector") if t.get(k))]
        missing = [p for p in named if p not in listed]
        if missing:
            raise CatalogueError(f"{where}: files lack {missing}")
        out[name] = ModelEntry(
            name,
            t["repo"],
            t["revision"],
            t["model"],
            t.get("shard"),
            list(t.get("args", [])),
            files,
            effort=dict(t.get("effort", {})),
            projector=t.get("projector"),
        )
    return out


class Catalogue:
    def __init__(self, settings: Settings, hub: Hub) -> None:
        self.settings = settings
        self._hub = hub
        self._vetted = load_vetted(settings.vetted) if settings.vetted else {}

    def vetted(self) -> list[ModelEntry]:
        return list(self._vetted.values())

    def get(self, name: str) -> ModelEntry:
        try:
            return self._vetted[name]
        except KeyError:
            raise CatalogueError(f"no vetted model {name!r}") from None

    async def search(self, query: str, limit: int | None = None) -> list[Hit]:
        found = await self._hub.search(query, limit or self.settings.search_limit)
        return [h for h in map(hit, found) if h is not None]

    async def pick(self, repo: str, commit: str) -> ModelEntry | None:
        """The repo's file this host runs at the commit, as an entry not yet registered, or None
        when it ships no such quant."""
        files = await self._hub.tree(repo, commit)
        chosen = pick_file(files, self.settings.quants)
        if chosen is None:
            return None
        parts = split_parts(chosen.path)
        by_path = {f.path: f for f in files}
        missing = [p for p in parts if p not in by_path]
        if missing:
            raise CatalogueError(f"{repo}@{commit[:8]}: split parts missing {missing}")
        files = [by_path[p] for p in parts]
        return ModelEntry(name_of(chosen.path), repo, commit, chosen.path, None, [], files)
