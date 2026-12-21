"""Registry persistence, Hugging Face pinning and verified downloads, disk usage, argv."""

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from local_llm.engine import LlamaServer
from local_llm.hub import Hub, HubError
from local_llm.registry import Capability, ModelEntry, Registry, RegistryError, RemoteFile
from local_llm.storage import Storage
from tests.fakes import FakeHub, config


def entry(name: str, files: dict[str, bytes], shard: str | None = None) -> ModelEntry:
    remote = [RemoteFile(p, len(b), hashlib.sha256(b).hexdigest()) for p, b in files.items()]
    return ModelEntry(name, "org/Repo-GGUF", "c0ffee", next(iter(files)), shard, [], remote)


def test_registry_persists_and_refuses_duplicates(tmp_path: Path) -> None:
    async def run() -> None:
        reg = Registry(tmp_path / "models.json")
        await reg.add(entry("tiny", {"a.gguf": b"x"}))
        with pytest.raises(RegistryError):
            await reg.add(entry("tiny", {"a.gguf": b"x"}))
        with pytest.raises(RegistryError):
            await reg.add(entry("Bad Name", {"a.gguf": b"x"}))
        await reg.mark_ready("tiny")
        again = Registry(tmp_path / "models.json")
        assert again.get("tiny").ready and again.get("tiny").files[0].bytes == 1
        await again.remove("tiny")
        assert Registry(tmp_path / "models.json").all() == []

    asyncio.run(run())


def test_hub_pins_describes_and_resumes(tmp_path: Path) -> None:
    async def run() -> None:
        data = b"weights" * 100
        fake = FakeHub({"q4/m.gguf": data})
        hub = Hub(httpx.MockTransport(fake))
        commit = await hub.commit("org/Repo-GGUF", "main")
        (f,) = await hub.describe("org/Repo-GGUF", commit, ["q4/m.gguf"])
        dest = tmp_path / "q4" / "m.gguf"
        dest.parent.mkdir()
        dest.with_name("m.gguf.part").write_bytes(data[:50])  # an interrupted download
        seen: list[int] = []
        await hub.fetch("org/Repo-GGUF", commit, f, dest, seen.append)
        assert dest.read_bytes() == data and seen[-1] == len(data)
        await hub.fetch("org/Repo-GGUF", commit, f, dest, seen.append)  # present: no download
        assert fake.downloads == 1
        with pytest.raises(HubError):
            await hub.describe("org/Repo-GGUF", commit, ["q4/missing.gguf"])
        await hub.aclose()

    asyncio.run(run())


def test_hub_downloads_a_shared_file_once(tmp_path: Path) -> None:
    async def run() -> None:
        data = b"vision" * 100
        fake = FakeHub({"mmproj.gguf": data})
        hub = Hub(httpx.MockTransport(fake))
        (f,) = await hub.describe("org/Repo-GGUF", "c0ffee", ["mmproj.gguf"])
        dest = tmp_path / "mmproj.gguf"
        await asyncio.gather(*(hub.fetch("org/Repo-GGUF", "c0ffee", f, dest, print) for _ in "ab"))
        assert dest.read_bytes() == data and fake.downloads == 1
        await hub.aclose()

    asyncio.run(run())


def test_hub_rejects_a_corrupt_download(tmp_path: Path) -> None:
    async def run() -> None:
        fake = FakeHub({"m.gguf": b"good"})
        hub = Hub(httpx.MockTransport(fake))
        bad = RemoteFile("m.gguf", 4, hashlib.sha256(b"else").hexdigest())
        with pytest.raises(HubError, match="sha256"):
            await hub.fetch("org/Repo-GGUF", "c0ffee", bad, tmp_path / "m.gguf", lambda n: None)
        assert not list(tmp_path.iterdir())
        await hub.aclose()

    asyncio.run(run())


def test_storage_counts_shared_and_untracked_and_frees_only_own(tmp_path: Path) -> None:
    storage = Storage(tmp_path)
    folder = storage.models_root / "Repo-GGUF"
    (folder / "q4").mkdir(parents=True)
    (folder / "q4" / "m.gguf").write_bytes(b"x" * 10)
    (folder / "engram.gguf_file").write_bytes(b"x" * 4)
    (folder / "stray.gguf").write_bytes(b"x" * 3)
    storage.slots_dir.mkdir()
    (storage.slots_dir / "a.bin").write_bytes(b"x" * 5)
    a = entry("a", {"q4/m.gguf": b"x" * 10, "engram.gguf_file": b"x" * 4}, "engram.gguf_file")
    b = entry("b", {"engram.gguf_file": b"x" * 4})
    usage = storage.usage([a, b])
    assert usage["models"][0] == {"name": "a", "bytes_on_disk": 14, "shared_bytes": 4}
    assert usage["untracked"] == [{"path": "Repo-GGUF/stray.gguf", "bytes": 3}]
    assert usage["cache"]["slot_files"] == 1 and usage["cache"]["slot_bytes"] == 5
    assert storage.remove_model_files(a, [b]) == 10
    assert (folder / "engram.gguf_file").exists() and not (folder / "q4").exists()
    assert storage.clear_slots() == 5


def test_argv_carries_shard_alias_and_model_args(tmp_path: Path) -> None:
    e = entry("tiny", {"q4/m.gguf": b"x", "e.gguf_file": b"y"}, "e.gguf_file")
    e = ModelEntry(e.name, e.repo, e.revision, e.model, e.shard, ["--temp", "1.0"], e.files)
    cmd = LlamaServer().launch(config(tmp_path), e, 7).argv
    assert cmd[cmd.index("--port") + 1] == "7"
    slots = tmp_path / ".cache" / "slots" / "tiny"
    assert cmd[cmd.index("--slot-save-path") + 1] == str(slots)
    folder = tmp_path / ".cache" / "models" / "Repo-GGUF"
    assert cmd[cmd.index("--model") + 1] == str(folder / "q4" / "m.gguf")
    assert cmd[cmd.index("--shard") + 1] == str(folder / "e.gguf_file")
    assert cmd[cmd.index("--alias") + 1] == "tiny"
    assert cmd[cmd.index("--ctx-size") + 1] == "8192"
    assert cmd[-2:] == ["--temp", "1.0"] and "--mmproj" not in cmd
    with_projector = ModelEntry(
        e.name, e.repo, e.revision, e.model, None, [], e.files, projector="p.gguf"
    )
    cmd = LlamaServer().launch(config(tmp_path), with_projector, 7).argv
    assert cmd[cmd.index("--mmproj") + 1] == str(folder / "p.gguf")


def test_vision_needs_a_projector_flag() -> None:
    e = entry("tiny", {"m.gguf": b"x"})
    assert e.capabilities() == [Capability.TEXT]
    for args in (["--mmproj", "p.gguf"], ["--mmproj=p.gguf"], ["-mm", "p.gguf"]):
        with_projector = ModelEntry(e.name, e.repo, e.revision, e.model, None, args, e.files)
        assert with_projector.capabilities() == [Capability.TEXT, Capability.VISION]


def test_a_models_table_overrides_the_server_defaults(tmp_path: Path) -> None:
    cfg = replace(config(tmp_path), models={"tiny": {"slots": 1, "ctx_per_slot": 1024}})
    e = entry("tiny", {"q4/m.gguf": b"x"}, None)
    cmd = LlamaServer().launch(cfg, e, 7).argv
    assert cmd[cmd.index("--parallel") + 1] == "1"
    assert cmd[cmd.index("--ctx-size") + 1] == "1024"
    assert cfg.server("other").slots == 2
