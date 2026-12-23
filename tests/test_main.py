"""The entry point's arguments: --server names the llama-server coderote ships."""

from pathlib import Path

import pytest

from local_llm import __main__ as entry
from local_llm.config import Config


def run(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> Config:
    served: list[Config] = []
    monkeypatch.setattr(entry, "create_app", lambda cfg: served.append(cfg) or cfg)
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **k: None)
    entry.main(argv)
    return served[0]


def test_server_beats_the_bundled_build_and_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = tmp_path / "libllamaserver.so"
    server.write_bytes(b"")
    server.chmod(0o755)
    bundled = tmp_path / "bundled" / "llama-server"
    bundled.parent.mkdir()
    bundled.write_bytes(b"")
    monkeypatch.setattr(entry, "BUNDLED_SERVER", bundled)
    argv = ["--state", str(tmp_path / "state"), "--platform", "android"]
    assert run(monkeypatch, [*argv, "--server", str(server)]).llama_server == str(server)
    assert run(monkeypatch, argv).llama_server == str(bundled)
    bundled.unlink()
    assert run(monkeypatch, argv).llama_server == "llama-server"


def test_a_server_that_cannot_run_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = tmp_path / "llama-server"
    plain.write_bytes(b"")
    plain.chmod(0o644)
    for missing in (plain, tmp_path / "absent"):
        with pytest.raises(SystemExit):
            run(monkeypatch, ["--state", str(tmp_path), "--server", str(missing)])
        assert "not an executable file" in capsys.readouterr().err
