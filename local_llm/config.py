"""Settings from config.toml; its comments say what each value means for the owner."""

from __future__ import annotations

import datetime
import os
import sys
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .asr.speech import Settings as SpeechSettings
from .catalogue import Settings as CatalogueSettings
from .plugins import Kind
from .reading.readers import Settings as ReadingSettings

OVERRIDE = "config.toml"  # in the state directory; its keys win over the platform's and defaults
PLATFORMS = "platforms"  # beside the bundled config.toml: one overlay per host kind
SEAMS = {kind.value for kind in Kind}
ASR, RECOGNISERS, READING = "asr", "recognisers", "reading"


class PlatformError(ValueError):
    """No overlay for the named host, or no host named where none can be told."""


def default_platform() -> str:
    """The overlay for this host: Android CPython says so; a Linux sysroot on the phone only
    through the variable Android's init sets for every process."""
    if sys.platform == "darwin":
        return "mac"
    if sys.platform == "android" or (sys.platform == "linux" and "ANDROID_ROOT" in os.environ):
        return "android"
    raise PlatformError(f"no platform known for sys.platform {sys.platform!r}: pass --platform")


def merge(raw: dict[str, Any], layer: dict[str, Any]) -> None:
    """A later layer's tables over `raw`, key by key; a seam table that names `use` picks
    another implementation, so it replaces the earlier table whole instead of mixing options.
    [asr.recognisers.<name>] follow the same rule one by one; [asr]'s other keys, the
    postprocess list among them, replace the earlier value."""
    for table, values in layer.items():
        if table in SEAMS and "use" in values:
            raw[table] = dict(values)
        elif table == ASR:
            asr = raw.setdefault(ASR, {})
            for key, value in values.items():
                if key == RECOGNISERS:
                    named = asr.setdefault(RECOGNISERS, {})
                    for name, t in value.items():
                        named[name] = dict(t) if "use" in t else {**named.get(name, {}), **t}
                else:
                    asr[key] = value
        else:
            raw.setdefault(table, {}).update(values)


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
    drift_max_distance: float
    fit_margin_gb: float
    seams: dict[str, dict[str, Any]] = field(default_factory=dict)  # [<kind>] tables as merged
    models: dict[str, dict[str, Any]] = field(default_factory=dict)  # [models.<name>] as written
    catalogue: CatalogueSettings = field(default_factory=CatalogueSettings)
    asr: SpeechSettings = field(default_factory=SpeechSettings)
    reading: ReadingSettings = field(default_factory=ReadingSettings)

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
    def load(defaults: Path, state: Path, llama_server: str, platform: str) -> Config:
        """config.toml, then platforms/<platform>.toml, then the state's config.toml."""
        raw = tomllib.loads(defaults.read_text())
        overlays = defaults.parent / PLATFORMS
        overlay = overlays / f"{platform}.toml"
        if not overlay.exists():
            known = sorted(p.stem for p in overlays.glob("*.toml"))
            raise PlatformError(f"no platform {platform!r}; known: {', '.join(known)}")
        merge(raw, tomllib.loads(overlay.read_text()))
        override = state / OVERRIDE
        if override.exists():
            merge(raw, tomllib.loads(override.read_text()))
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
            drift_max_distance=claude["drift_max_distance"],
            fit_margin_gb=raw["fit"]["margin_gb"],
            seams={kind: raw[kind] for kind in SEAMS if kind in raw},
            models=raw.get("models", {}),
            catalogue=CatalogueSettings.from_table(raw.get("catalogue", {}), defaults.parent),
            asr=SpeechSettings.from_table(raw.get(ASR, {}), defaults.parent),
            reading=ReadingSettings.from_table(raw.get(READING, {}), defaults.parent),
        )
