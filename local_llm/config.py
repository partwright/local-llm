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
    slot_cache_gb: float
    upstream: str
    quant: str
    slots: int
    idle_unload_s: float
    env: dict[str, str]

    @property
    def cache(self) -> Path:
        return self.root / ".cache"

    @staticmethod
    def load(path: Path) -> Config:
        raw = tomllib.loads(path.read_text())
        proxy, model = raw["proxy"], raw["model"]
        return Config(
            root=path.resolve().parent,
            host=proxy["host"],
            port=proxy["port"],
            slot_cache_gb=proxy["slot_cache_gb"],
            upstream=model["upstream"],
            quant=model["quant"],
            slots=model["slots"],
            idle_unload_s=model["idle_unload_minutes"] * 60,
            env={k: str(v) for k, v in model.get("env", {}).items()},
        )
