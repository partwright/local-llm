"""The `engine` seam: llama-server's command line and environment from config, the platform
overlays' tables, core pinning from sysfs, and the supervisor starting what the engine says."""

import asyncio
import sys
from pathlib import Path

import pytest

from local_llm.config import Config
from local_llm.engine import Launch, LlamaServer, cpu_max_khz, fastest_cores_mask
from local_llm.plugins import Kind, build
from local_llm.progress import Slots
from local_llm.supervisor import Supervisor
from tests.fakes import config
from tests.test_models import entry

ROOT = Path(__file__).resolve().parent.parent


def cpus(root: Path, khz: dict[int, int]) -> Path:
    """A sysfs cpu tree with these top clocks, and one CPU whose clock is unreadable."""
    for cpu, value in khz.items():
        (root / f"cpu{cpu}" / "cpufreq").mkdir(parents=True)
        (root / f"cpu{cpu}" / "cpufreq" / "cpuinfo_max_freq").write_text(f"{value}\n")
    (root / "cpu99").mkdir()
    (root / "cpufreq").mkdir()  # not a CPU
    return root


# the S26 Ultra's clocks as coderote read them: cpu6-7 4.74 GHz, the other six 3.63
S26 = {i: 4740000 if i in (6, 7) else 3630000 for i in range(8)}


def test_the_fastest_cores_then_the_lowest_numbered(tmp_path: Path) -> None:
    khz = cpu_max_khz(cpus(tmp_path, S26))
    assert khz == S26
    assert fastest_cores_mask(khz, 4) == "0xc3"
    assert fastest_cores_mask(khz, 8) is None and fastest_cores_mask({}, 4) is None


def test_defaults_add_nothing_beyond_todays_flags(tmp_path: Path) -> None:
    launch = LlamaServer().launch(config(tmp_path), entry("tiny", {"m.gguf": b"x"}), 7)
    for flag in ("--threads", "--cpu-mask", "--cpu-strict", "--batch-size"):
        assert flag not in launch.argv
    assert launch.env == {}
    assert launch.argv[launch.argv.index("--cache-ram") + 1] == "0"
    log = launch.argv[launch.argv.index("--log-file") + 1]
    assert log == str(tmp_path / ".cache" / "logs" / "server-tiny.log")


def test_host_options_go_before_the_models_own_args(tmp_path: Path) -> None:
    e = entry("tiny", {"m.gguf": b"x"})
    e = type(e)(e.name, e.repo, e.revision, e.model, None, ["--no-repack"], e.files)
    engine = LlamaServer(
        threads=4,
        cpu_mask="fastest",
        cpu_strict=True,
        batch_size=512,
        args=["--jinja"],
        env={"GGML_TOTAL_THREADS": "4"},
        cpus=str(cpus(tmp_path / "sys", S26)),
    )
    launch = engine.launch(config(tmp_path), e, 7)
    tail = launch.argv[launch.argv.index("--threads") :]
    assert tail == [
        "--threads", "4", "--cpu-mask", "0xc3", "--cpu-strict", "1",
        "--batch-size", "512", "--jinja", "--no-repack",
    ]  # fmt: skip
    assert launch.env == {"GGML_TOTAL_THREADS": "4"}
    literal = LlamaServer(cpu_mask="0x3").launch(config(tmp_path), e, 7).argv
    assert literal[literal.index("--cpu-mask") + 1] == "0x3" and "--cpu-strict" not in literal


def test_fastest_without_clocks_runs_unpinned_and_needs_threads(tmp_path: Path) -> None:
    engine = LlamaServer(threads=4, cpu_mask="fastest", cpus=str(tmp_path / "none"))
    argv = engine.launch(config(tmp_path), entry("tiny", {"m.gguf": b"x"}), 7).argv
    assert "--cpu-mask" not in argv and "--threads" in argv
    with pytest.raises(ValueError, match="needs threads"):
        LlamaServer(cpu_mask="fastest")


def test_each_platform_builds_its_engine_and_progress(tmp_path: Path) -> None:
    mac = Config.load(ROOT / "config.toml", tmp_path, "", "mac")
    assert isinstance(build(Kind.ENGINE, mac.seams["engine"]), LlamaServer)
    assert isinstance(build(Kind.PROGRESS, mac.seams["progress"]), Slots)
    android = Config.load(ROOT / "config.toml", tmp_path, "", "android")
    phone = build(Kind.ENGINE, android.seams["engine"])
    assert (phone.threads, phone.cpu_mask, phone.cpu_strict, phone.batch_size) == (
        4, "fastest", True, 512,
    )  # fmt: skip
    assert phone.env == {"GGML_KLEIDIAI_SME": "4", "GGML_TOTAL_THREADS": "4"}
    assert isinstance(build(Kind.PROGRESS, android.seams["progress"]), Slots)


def test_the_supervisor_starts_the_engines_argv_with_its_env(tmp_path: Path) -> None:
    seen = tmp_path / "seen"
    code = f"import os, time; open({str(seen)!r}, 'w').write(os.environ['X']); time.sleep(60)"

    async def healthy() -> bool:
        return seen.exists() and seen.read_text() != ""

    async def run() -> None:
        sup = Supervisor(
            command=lambda model: Launch([sys.executable, "-c", code], {"X": model}),
            healthy=healthy,
            idle_s=60,
            log_path=tmp_path / "serve.out",
            on_stop=lambda: None,
        )
        await sup.load("q4")
        await sup.unload()

    asyncio.run(run())
    assert seen.read_text() == "q4"
