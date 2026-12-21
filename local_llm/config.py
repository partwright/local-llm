"""Settings from config.toml; its comments say what each value means for the owner."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

OVERRIDE = "config.toml"  # in the state directory; its keys win over the defaults


def default_state() -> Path:
    """The lab's per-project config path, so a redeploy of the app never touches the state."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "partlab" / "local-llm"


@dataclass(frozen=True)
class Config:
    state: Path
    llama_server: str
    host: str
    port: int
    server_port: int
    default_model: str
    slots: int
    ctx_per_slot: int
    kv_type: str
    idle_unload_s: float
    slot_cache_gb: float
    prefix_min_chars: int
    drift_max_distance: float
    fit_margin_gb: float
    working_set_gb: float  # 0: ask Metal

    @property
    def upstream(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    @staticmethod
    def load(defaults: Path, state: Path, llama_server: str) -> Config:
        raw = tomllib.loads(defaults.read_text())
        override = state / OVERRIDE
        if override.exists():
            for table, values in tomllib.loads(override.read_text()).items():
                raw.setdefault(table, {}).update(values)
        proxy, server, claude = raw["proxy"], raw["server"], raw["claude"]
        return Config(
            state=state,
            llama_server=llama_server,
            host=proxy["host"],
            port=proxy["port"],
            server_port=server["port"],
            default_model=server["default_model"],
            slots=server["slots"],
            ctx_per_slot=server["ctx_per_slot"],
            kv_type=server["kv_type"],
            idle_unload_s=server["idle_unload_minutes"] * 60,
            slot_cache_gb=server["slot_cache_gb"],
            prefix_min_chars=server["prefix_min_chars"],
            drift_max_distance=claude["drift_max_distance"],
            fit_margin_gb=raw["fit"]["margin_gb"],
            working_set_gb=raw["fit"]["working_set_gb"],
        )
