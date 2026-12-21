"""Seams that switch implementation: a built-in or a dotted path named by a config table
`{use = "<name>", <options>}`, or an instance passed from code, which wins. Built-ins import on
first use, so a host never loads another host's dependencies."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .budget import Budget

if TYPE_CHECKING:  # both import config, which imports this module
    from .engine import Engine
    from .progress import Progress


class Kind(StrEnum):
    BUDGET = "budget"
    PREFIX = "prefix"
    ENGINE = "engine"
    PROGRESS = "progress"
    RECOGNISER = "recogniser"
    POSTPROCESS = "postprocess"


BUILTIN: dict[Kind, dict[str, str]] = {
    Kind.BUDGET: {
        "metal": "local_llm.budget:Metal",
        "meminfo": "local_llm.budget:MemInfo",
        "fixed": "local_llm.budget:Fixed",
    },
    Kind.PREFIX: {},
    Kind.ENGINE: {"llama-server": "local_llm.engine:LlamaServer"},
    Kind.PROGRESS: {
        "slots": "local_llm.progress:Slots",
        "log": "local_llm.progress:Log",
    },
    Kind.RECOGNISER: {},
    Kind.POSTPROCESS: {},
}


class PluginError(ValueError):
    """A seam's config names nothing that loads or passes options it does not take."""


@dataclass(frozen=True)
class Plugins:
    """Instances from code; each one set replaces its seam's config table."""

    budget: Budget | None = None
    engine: Engine | None = None
    progress: Progress | None = None


def resolve(kind: Kind, spec: str) -> Any:
    """The factory a built-in name or a "pkg.mod:Attr" path names."""
    path = spec if ":" in spec else BUILTIN[kind].get(spec)
    if path is None:
        names = ", ".join(sorted(BUILTIN[kind])) or "none yet"
        raise PluginError(f"[{kind}] use = {spec!r}: no such built-in ({names}) or pkg.mod:Attr")
    module, _, attr = path.partition(":")
    try:
        return getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as e:
        raise PluginError(f"[{kind}] use = {spec!r}: {e}") from e


def build(kind: Kind, table: dict[str, Any] | None) -> Any:
    """The seam's instance from its config table; the other keys are constructor keywords."""
    if not table or "use" not in table:
        names = ", ".join(sorted(BUILTIN[kind])) or "none yet"
        raise PluginError(f"[{kind}]: no `use`; a built-in ({names}) or pkg.mod:Attr")
    options = {k: v for k, v in table.items() if k != "use"}
    factory = resolve(kind, table["use"])
    try:
        inspect.signature(factory).bind(**options)
    except TypeError as e:
        raise PluginError(f"[{kind}] use = {table['use']!r}: {e}") from e
    return factory(**options)
