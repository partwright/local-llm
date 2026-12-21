"""The catalogue: vetted files, split GGUFs, Hugging Face search and pick, the host allowlist."""

import asyncio
import hashlib
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm.app import create_app
from local_llm.catalogue import (
    CatalogueError,
    Settings,
    load_vetted,
    name_of,
    pick_file,
    split_parts,
)
from local_llm.config import Config
from local_llm.hub import Hub, HubError
from local_llm.plugins import Plugins
from local_llm.registry import RemoteFile
from tests.fakes import FakeEngine, FakeHub, FakeLlama, config

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "c0ffee" + "0" * 34
SPLIT_FILES = {"m-Q4_K_M-00001-of-00002.gguf": b"a" * 32, "m-Q4_K_M-00002-of-00002.gguf": b"b" * 8}


def remote(path: str, data: bytes = b"") -> RemoteFile:
    return RemoteFile(path, len(data), hashlib.sha256(data).hexdigest())


def vetted_toml(files: dict[str, bytes], model: str, extra: str = "") -> str:
    rows = ",\n".join(
        f'{{ path = "{p}", bytes = {len(b)}, sha256 = "{hashlib.sha256(b).hexdigest()}" }}'
        for p, b in files.items()
    )
    return (
        f'[models."m"]\nrepo = "org/M-GGUF"\nrevision = "{COMMIT}"\nmodel = "{model}"\n'
        f'args = ["--no-repack"]\n{extra}files = [\n{rows},\n]\n'
    )


def test_split_parts_follow_the_first_and_refuse_a_later_one() -> None:
    assert split_parts("q/m-00001-of-00003.gguf") == [
        "q/m-00001-of-00003.gguf",
        "q/m-00002-of-00003.gguf",
        "q/m-00003-of-00003.gguf",
    ]
    assert split_parts("m.gguf") == ["m.gguf"]
    with pytest.raises(CatalogueError, match="first part"):
        split_parts("m-00002-of-00003.gguf")
    assert name_of("UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf") == (
        "qwen4-35b-a3b-ud-iq1_s"
    )


def test_the_picked_file_is_the_preferred_quant_never_a_companion_or_later_part() -> None:
    files = [
        remote(p)
        for p in [
            "mmproj-x-Q4_K_M.gguf",
            "mtp-x-Q4_K_M.gguf",
            "x-Q8_0.gguf",
            "x-Q4_0.gguf",
            "x-Q4_K_M-00002-of-00002.gguf",
            "x-Q4_K_M-00001-of-00002.gguf",
            "sub/x-Q4_K_M.gguf",
            "README.md",
        ]
    ]
    quants = Settings().quants
    assert (chosen := pick_file(files, quants)) and chosen.path == "x-Q4_K_M-00001-of-00002.gguf"
    rest = [f for f in files if "K_M" not in f.path or "mtp" in f.path]
    assert (chosen := pick_file(rest, quants)) and chosen.path == "x-Q4_0.gguf"
    assert pick_file([f for f in rest if "Q4" not in f.path], quants) is None


def test_a_vetted_file_must_pin_a_commit_and_list_every_part(tmp_path: Path) -> None:
    path = tmp_path / "v.toml"
    first = "m-Q4_K_M-00001-of-00002.gguf"
    path.write_text(vetted_toml(SPLIT_FILES, first))
    (e,) = load_vetted(path).values()
    assert e.revision == COMMIT and e.args == ["--no-repack"] and len(e.files) == 2
    path.write_text(vetted_toml({first: SPLIT_FILES[first]}, first))
    with pytest.raises(CatalogueError, match="00002"):
        load_vetted(path)
    path.write_text(vetted_toml(SPLIT_FILES, first).replace(COMMIT, "main"))
    with pytest.raises(CatalogueError, match="commit"):
        load_vetted(path)
    path.write_text(vetted_toml(SPLIT_FILES, first, 'sha = "x"\n'))
    with pytest.raises(CatalogueError, match="unknown"):
        load_vetted(path)


def test_each_platform_names_a_vetted_file_that_loads(tmp_path: Path) -> None:
    for platform in ("mac", "android"):
        cfg = Config.load(ROOT / "config.toml", tmp_path, "llama-server", platform)
        assert cfg.catalogue.vetted and cfg.catalogue.vetted.exists()
        load_vetted(cfg.catalogue.vetted)
    phone = load_vetted(ROOT / "platforms" / "catalogue" / "android.toml")
    big = phone["qwen4-35b-a3b-ud-iq1_s"]
    assert big.args == ["--no-repack"] and len(big.files) == 2
    assert all(name == name_of(e.model) for name, e in phone.items())


def test_a_redirect_reaches_only_an_allowed_host(tmp_path: Path) -> None:
    async def run(hosts: tuple[str, ...]) -> None:
        fake = FakeHub({"m.gguf": b"w" * 10}, cdn="cdn.example")
        hub = Hub(httpx.MockTransport(fake), hosts)
        try:
            dest = tmp_path / "-".join(hosts) / "m.gguf"
            await hub.fetch("org/M", "c0ffee", remote("m.gguf", b"w" * 10), dest, print)
        finally:
            await hub.aclose()

    asyncio.run(run(("huggingface.co", "cdn.example")))
    with pytest.raises(HubError, match="cdn.example"):
        asyncio.run(run(("huggingface.co",)))


def client(tmp_path: Path, fake_hub: FakeHub, vetted: Path | None = None) -> TestClient:
    cfg = config(tmp_path)
    cfg = replace(cfg, catalogue=replace(cfg.catalogue, vetted=vetted))
    app = create_app(
        cfg,
        transport=httpx.MockTransport(FakeLlama()),
        hub_transport=httpx.MockTransport(fake_hub),
        plugins=Plugins(engine=FakeEngine()),
    )
    return TestClient(app)


def on_disk(root: Path) -> list[str]:
    return sorted(p.name for p in (root / ".cache" / "models").rglob("*.gguf"))


def wait_ready(c: TestClient, name: str) -> None:
    for _ in range(100):
        if c.get(f"/admin/models/{name}").json()["download"]["state"] == "ready":
            return
        time.sleep(0.02)
    raise AssertionError("download never finished")


def test_a_vetted_model_installs_without_asking_the_api(tmp_path: Path) -> None:
    hub = FakeHub(SPLIT_FILES, commit=COMMIT)
    path = tmp_path / "v.toml"
    path.write_text(vetted_toml(SPLIT_FILES, "m-Q4_K_M-00001-of-00002.gguf"))
    with client(tmp_path, hub, path) as c:
        (row,) = c.get("/admin/catalogue").json()
        assert row["name"] == "m" and not row["registered"] and row["total_bytes"] == 40
        assert c.post("/admin/catalogue/m").status_code == 202
        wait_ready(c, "m")
        assert c.get("/admin/catalogue").json()[0]["registered"]
        assert c.post("/admin/catalogue/m").status_code == 409
        assert c.post("/admin/catalogue/nope").status_code == 404
    assert hub.trees == 0 and hub.searches == []
    assert on_disk(tmp_path) == sorted(SPLIT_FILES)


def test_a_search_hit_is_picked_then_added_with_every_split_part(tmp_path: Path) -> None:
    hits = [
        {
            "id": "org/M-GGUF",
            "sha": COMMIT,
            "downloads": 7,
            "gguf": {"total": 100, "context_length": 4096, "chat_template": "{% if tools %}"},
            "cardData": {"license": "mit"},
        },
        {"id": "org/no-commit"},
    ]
    hub = FakeHub(SPLIT_FILES, commit=COMMIT, hits=hits)
    with client(tmp_path, hub) as c:
        (hit,) = c.get("/admin/catalogue/search", params={"q": "m"}).json()
        assert hit["tools"] and hit["license"] == "mit" and hit["context_max"] == 4096
        assert hub.searches[0]["filter"] == "gguf" and hub.trees == 0
        pick = c.get("/admin/catalogue/pick", params={"repo": hit["repo"], "commit": COMMIT})
        assert pick.status_code == 200, pick.text
        picked = pick.json()
        assert picked["name"] == "m-q4_k_m" and len(picked["files"]) == 2
        body = {k: picked[k] for k in ("name", "repo", "revision", "model")}
        assert c.post("/admin/models", json=body).status_code == 202
        wait_ready(c, "m-q4_k_m")
    assert on_disk(tmp_path) == sorted(SPLIT_FILES)
    hub.files = {"README.gguf": b"x"}
    with client(tmp_path / "b", hub) as c:
        r = c.get("/admin/catalogue/pick", params={"repo": "org/M-GGUF", "commit": COMMIT})
        assert r.status_code == 404
