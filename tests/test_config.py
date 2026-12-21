"""Per-model server settings: [server]'s values under each [models.<name>] table, and when a kept
model may unload."""

import datetime
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fakes import config


def at(hhmm: str) -> datetime.time:
    return datetime.time.fromisoformat(hhmm)


def test_a_model_takes_its_own_values_over_the_defaults(tmp_path: Path) -> None:
    models = {"big": {"slots": 1, "idle_unload_minutes": 5}, "small": {"keep_loaded": True}}
    cfg = replace(config(tmp_path), models=models)
    assert cfg.server("big").slots == 1 and cfg.server("big").idle_unload_s == 300
    assert cfg.server("big").ctx_per_slot == cfg.ctx_per_slot
    assert cfg.kept() == ["small"]


def test_an_unknown_key_or_a_bad_window_fails_at_once(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="slot"):
        replace(config(tmp_path), models={"m": {"slot": 1}}).server("m")
    with pytest.raises(ValueError):
        replace(config(tmp_path), models={"m": {"unload_windows": ["late"]}}).server("m")


def test_a_kept_model_may_unload_only_inside_a_window(tmp_path: Path) -> None:
    windows = {"keep_loaded": True, "unload_windows": ["23:30-07:00", "13:00-14:00"]}
    cfg = replace(config(tmp_path), models={"kept": windows, "always": {"keep_loaded": True}})
    kept = cfg.server("kept")
    assert kept.may_unload(at("02:00")) and kept.may_unload(at("23:45"))
    assert kept.may_unload(at("13:30")) and not kept.may_unload(at("12:00"))
    assert not kept.may_unload(at("07:00"))
    assert not cfg.server("always").may_unload(at("03:00"))
    assert cfg.server("other").may_unload(at("12:00"))
