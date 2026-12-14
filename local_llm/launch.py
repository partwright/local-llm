"""The llama-server command line for a model, and the parameters a speed sample is keyed by."""

from __future__ import annotations

from typing import TypedDict

from .config import Config
from .registry import ModelEntry


class ServerParams(TypedDict):
    """What changes decode speed besides the request itself; a change starts a new group."""

    slots: int
    ctx_per_slot: int
    kv_type: str
    args: list[str]


def server_params(cfg: Config, entry: ModelEntry) -> ServerParams:
    return ServerParams(
        slots=cfg.slots, ctx_per_slot=cfg.ctx_per_slot, kv_type=cfg.kv_type, args=entry.args
    )


def argv(cfg: Config, entry: ModelEntry) -> list[str]:
    folder = entry.folder(cfg.state / "models")
    shard = ["--shard", str(folder / entry.shard)] if entry.shard else []
    projector = ["--mmproj", str(folder / entry.projector)] if entry.projector else []
    return [
        cfg.llama_server,
        "--model", str(folder / entry.model),
        *shard,
        *projector,
        "--alias", entry.name,
        "--host", "127.0.0.1",
        "--port", str(cfg.server_port),
        "--parallel", str(cfg.slots),
        "--ctx-size", str(cfg.slots * cfg.ctx_per_slot),
        "--flash-attn", "on",
        # the proxy restores state from files; llama-server's RAM prompt cache would double it
        "--cache-ram", "0",
        "--cache-type-k", cfg.kv_type,
        "--cache-type-v", cfg.kv_type,
        "--slot-save-path", str(cfg.state / "slots"),
        "--load-mode", "mmap",
        "--metrics",
        "--log-file", str(cfg.state / "logs" / "server.log"),
        *entry.args,
    ]  # fmt: skip
