"""Settings from config.toml; its comments say what each value means for the owner."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    root: Path
    host: str
    port: int
    server_port: int
    default_model: str
    slots: int
    ctx_per_slot: int
    kv_type: str
    idle_unload_s: float
    slot_cache_gb: float

    @property
    def cache(self) -> Path:
        return self.root / ".cache"

    @property
    def upstream(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    @staticmethod
    def load(path: Path) -> Config:
        raw = tomllib.loads(path.read_text())
        proxy, server = raw["proxy"], raw["server"]
        return Config(
            root=path.resolve().parent,
            host=proxy["host"],
            port=proxy["port"],
            server_port=server["port"],
            default_model=server["default_model"],
            slots=server["slots"],
            ctx_per_slot=server["ctx_per_slot"],
            kv_type=server["kv_type"],
            idle_unload_s=server["idle_unload_minutes"] * 60,
            slot_cache_gb=server["slot_cache_gb"],
        )
