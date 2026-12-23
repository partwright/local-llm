"""Seams that switch implementation: a built-in or a dotted path named by a config table
`{use = "<name>", <options>}`, or an instance passed from code, which wins. Built-ins import on
first use, so a host never loads another host's dependencies."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .budget import Budget

if TYPE_CHECKING:  # both import config, which imports this module
    from .asr.protocols import Postprocess, Recogniser
    from .engine import Engine
    from .prefixes import Prefix
    from .progress import Progress
    from .reading.readers import OpenModel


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
    Kind.PREFIX: {
        "chain": "local_llm.prefixes:Chained",
        "last-special": "local_llm.prefixes:LastSpecial",
    },
    Kind.ENGINE: {"llama-server": "local_llm.engine:LlamaServer"},
    Kind.PROGRESS: {
        "slots": "local_llm.progress:Slots",
        "log": "local_llm.progress:Log",
    },
    Kind.RECOGNISER: {
        "sherpa-onnx": "local_llm.asr.sherpa:Sherpa",
        "pipe": "local_llm.asr.pipe:Pipe",
    },
    Kind.POSTPROCESS: {"wordfix": "local_llm.asr.wordfix:WordFix"},
}


class PluginError(ValueError):
    """A seam's config names nothing that loads or passes options it does not take."""


@dataclass(frozen=True)
class Plugins:
    """Instances from code; each one set replaces its seam's config table."""

    budget: Budget | None = None
    prefix: Prefix | None = None
    engine: Engine | None = None
    progress: Progress | None = None
    recognisers: dict[str, Recogniser] | None = None  # by name, over config's of that name
    postprocess: list[Postprocess] | None = None  # in place of config's list
    reading: OpenModel | None = None  # opens the readers' ONNX models in place of onnxruntime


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


def build(
    kind: Kind,
    table: dict[str, Any] | None,
    where: str | None = None,
    context: Mapping[str, Any] | None = None,
) -> Any:
    """The seam's instance from its config table; the other keys are constructor keywords.
    `context` holds what the host knows, such as the state directory: passed to a constructor
    that names it, unless the table sets it. `where` names the table in errors."""
    where = where or f"[{kind}]"
    if not table or "use" not in table:
        names = ", ".join(sorted(BUILTIN[kind])) or "none yet"
        raise PluginError(f"{where}: no `use`; a built-in ({names}) or pkg.mod:Attr")
    options = {k: v for k, v in table.items() if k != "use"}
    factory = resolve(kind, table["use"])
    signature = inspect.signature(factory)
    given = {k: v for k, v in (context or {}).items() if k in signature.parameters}
    given = {k: v for k, v in given.items() if k not in options}
    try:
        signature.bind(**options, **given)
    except TypeError as e:
        raise PluginError(f"{where} use = {table['use']!r}: {e}") from e
    return factory(**options, **given)


def build_named(
    kind: Kind, tables: Mapping[str, dict[str, Any]], where: str, context: Mapping[str, Any]
) -> dict[str, Any]:
    """Named instances of one seam, `[<where>.<name>]` tables, each its own `use`."""
    return {
        name: build(kind, table, f"[{where}.{name}]", context) for name, table in tables.items()
    }


def build_list(
    kind: Kind, tables: list[dict[str, Any]], where: str, context: Mapping[str, Any]
) -> list[Any]:
    """A seam applied in order: `<where> = [{use = ...}, ...]`."""
    return [build(kind, table, f"{where}[{i}]", context) for i, table in enumerate(tables)]
