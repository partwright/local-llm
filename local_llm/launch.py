"""Where a model's server keeps its slot files and log, and the parameters a speed sample is keyed
by; the command line is the `engine` seam's."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from .config import Config, Server
from .registry import ModelEntry


class ServerParams(TypedDict):
    """What changes decode speed besides the request itself; a change starts a new group."""

    slots: int
    ctx_per_slot: int
    kv_type: str
    args: list[str]


def server_params(server: Server, entry: ModelEntry) -> ServerParams:
    return ServerParams(
        slots=server.slots,
        ctx_per_slot=server.ctx_per_slot,
        kv_type=server.kv_type,
        args=entry.args,
    )


def slots_dir(cfg: Config, model: str) -> Path:
    """Each model's own: a state saved by one is garbage to another."""
    return cfg.state / "slots" / model


def server_log(cfg: Config, model: str) -> Path:
    """Where the model's server writes its log; the `log` progress built-in reads it."""
    return cfg.state / "logs" / f"server-{model}.log"
