"""The llama-server command line for a model, and the parameters a speed sample is keyed by."""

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


def argv(cfg: Config, entry: ModelEntry, port: int) -> list[str]:
    server = cfg.server(entry.name)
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
        "--port", str(port),
        "--parallel", str(server.slots),
        "--ctx-size", str(server.slots * server.ctx_per_slot),
        "--flash-attn", "on",
        # the proxy restores state from files; llama-server's RAM prompt cache would double it
        "--cache-ram", "0",
        "--cache-type-k", server.kv_type,
        "--cache-type-v", server.kv_type,
        "--slot-save-path", str(slots_dir(cfg, entry.name)),
        "--load-mode", "mmap",
        "--metrics",
        "--log-file", str(cfg.state / "logs" / f"server-{entry.name}.log"),
        *entry.args,
    ]  # fmt: skip
