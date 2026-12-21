"""Seams: a config table or a code instance picks the implementation; each budget built-in, and
the platform overlay between the defaults and the state's config.toml."""

from pathlib import Path

import pytest

from local_llm.budget import BudgetError, Fixed, MemInfo
from local_llm.config import Config, PlatformError
from local_llm.plugins import BUILTIN, Kind, PluginError, build, resolve
from tests.fakes import FakeBudget

ROOT = Path(__file__).resolve().parent.parent
GIB = 2**30


def test_every_kind_has_a_builtin_table() -> None:
    assert set(BUILTIN) == set(Kind)


def test_a_builtin_name_and_a_dotted_path_resolve() -> None:
    assert resolve(Kind.BUDGET, "fixed") is Fixed
    assert resolve(Kind.BUDGET, "tests.fakes:FakeBudget") is FakeBudget
    assert build(Kind.BUDGET, {"use": "tests.fakes:FakeBudget", "bytes_": 9}).bytes() == 9


def test_a_bad_name_lists_the_builtins() -> None:
    with pytest.raises(PluginError, match="fixed, meminfo, metal"):
        resolve(Kind.BUDGET, "gpu")
    with pytest.raises(PluginError, match="No module"):
        resolve(Kind.BUDGET, "no.such:Thing")
    with pytest.raises(PluginError, match="no `use`"):
        build(Kind.BUDGET, {})


def test_an_unknown_or_missing_option_fails_naming_the_table() -> None:
    with pytest.raises(PluginError, match=r"\[budget\] use = 'fixed'.*size"):
        build(Kind.BUDGET, {"use": "fixed", "gb": 1, "size": 2})
    with pytest.raises(PluginError, match=r"\[budget\] use = 'meminfo'.*share"):
        build(Kind.BUDGET, {"use": "meminfo"})


def test_meminfo_takes_its_share_of_memtotal(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       15400000 kB\nMemFree:  1000 kB\n")
    assert MemInfo(share=0.4, path=str(meminfo)).bytes() == int(15400000 * 1024 * 0.4)
    meminfo.write_text("MemFree:  1000 kB\n")
    with pytest.raises(BudgetError, match="no MemTotal"):
        MemInfo(share=0.4, path=str(meminfo)).bytes()
    with pytest.raises(BudgetError, match="unreadable"):
        MemInfo(share=0.4, path=str(tmp_path / "none")).bytes()
    with pytest.raises(ValueError):
        MemInfo(share=1.5)


def test_fixed_is_gib() -> None:
    assert Fixed(gb=2).bytes() == 2 * GIB
    with pytest.raises(ValueError):
        Fixed(gb=0)


def test_an_unknown_budget_stops_the_app(tmp_path: Path) -> None:
    from dataclasses import replace

    from local_llm.app import create_app
    from tests.fakes import config

    with pytest.raises(PluginError, match="no `use`"):
        create_app(replace(config(tmp_path), seams={}))
    bad = {"budget": {"use": "meminfo", "share": 0.4, "path": str(tmp_path / "none")}}
    with pytest.raises(BudgetError):
        create_app(replace(config(tmp_path), seams=bad))


def test_a_budget_from_code_wins_over_config(tmp_path: Path) -> None:
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from local_llm.app import create_app
    from local_llm.plugins import Plugins
    from tests.fakes import config

    called = []

    class Spy(FakeBudget):
        def bytes(self) -> int:
            called.append(1)
            return GIB

    # config names a budget that cannot load; the instance from code is used instead
    seams = config(tmp_path).seams | {"budget": {"use": "no.such:Thing"}}
    cfg = replace(config(tmp_path), seams=seams)
    with TestClient(create_app(cfg, plugins=Plugins(budget=Spy()))):
        assert called == [1]


def test_the_overlay_sits_between_defaults_and_state(tmp_path: Path) -> None:
    mac = Config.load(ROOT / "config.toml", tmp_path, "", "mac")
    assert mac.seams["budget"] == {"use": "metal"}
    android = Config.load(ROOT / "config.toml", tmp_path, "", "android")
    assert android.seams["budget"] == {"use": "meminfo", "share": 0.4}
    # the state's table without `use` changes an option; with `use` it replaces the table
    (tmp_path / "config.toml").write_text("[budget]\nshare = 0.5\n")
    tuned = Config.load(ROOT / "config.toml", tmp_path, "", "android")
    assert tuned.seams["budget"] == {"use": "meminfo", "share": 0.5}
    (tmp_path / "config.toml").write_text('[budget]\nuse = "fixed"\ngb = 8\n')
    fixed = Config.load(ROOT / "config.toml", tmp_path, "", "android")
    assert fixed.seams["budget"] == {"use": "fixed", "gb": 8}


def test_an_unknown_platform_lists_the_known(tmp_path: Path) -> None:
    with pytest.raises(PlatformError, match="android, mac"):
        Config.load(ROOT / "config.toml", tmp_path, "", "windows")
