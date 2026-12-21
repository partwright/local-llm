"""Settings from config.toml; its comments say what each value means for the owner."""

from __future__ import annotations

import datetime
import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

OVERRIDE = "config.toml"  # in the state directory; its keys win over the defaults


def default_state() -> Path:
    """The lab's per-project config path, so a redeploy of the app never touches the state."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "partlab" / "local-llm"


@dataclass(frozen=True)
class Server:
    """How one model's llama-server runs: [server]'s values, then its own [models.<name>] table."""

    slots: int
    ctx_per_slot: int
    kv_type: str
    idle_unload_s: float  # 0: never for being idle
    keep_loaded: bool  # loaded at start and again whenever it is down, outside unload_windows
    unload_windows: tuple[str, ...]  # local "HH:MM-HH:MM"; a kept model may unload only inside

    def may_unload(self, now: datetime.time) -> bool:
        """Whether idleness may unload it now: always, unless kept, then only inside a window."""
        return not self.keep_loaded or any(_inside(w, now) for w in self.unload_windows)


def _inside(window: str, now: datetime.time) -> bool:
    start, end = (datetime.time.fromisoformat(t.strip()) for t in window.split("-"))
    return start <= now < end if start <= end else now >= start or now < end


SERVER_KEYS = {
    "slots",
    "ctx_per_slot",
    "kv_type",
    "idle_unload_minutes",
    "keep_loaded",
    "unload_windows",
}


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
    models: dict[str, dict[str, Any]] = field(default_factory=dict)  # [models.<name>] as written

    @property
    def defaults(self) -> Server:
        return Server(self.slots, self.ctx_per_slot, self.kv_type, self.idle_unload_s, False, ())

    def server(self, model: str) -> Server:
        own = self.models.get(model, {})
        unknown = own.keys() - SERVER_KEYS
        if unknown:
            raise ValueError(f"[models.{model}]: unknown {sorted(unknown)}")
        values = {k: v for k, v in own.items() if k != "idle_unload_minutes"}
        if "idle_unload_minutes" in own:
            values["idle_unload_s"] = own["idle_unload_minutes"] * 60
        if "unload_windows" in values:
            values["unload_windows"] = tuple(values["unload_windows"])
            for window in values["unload_windows"]:
                _inside(window, datetime.time())  # a malformed one fails at start, not at night
        return replace(self.defaults, **values)

    def kept(self) -> list[str]:
        """Models to hold loaded."""
        return [name for name in self.models if self.server(name).keep_loaded]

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
            models=raw.get("models", {}),
        )
