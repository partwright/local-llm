"""The HTTP surface against fake llama-server and Hugging Face: public index, token rule,
model add and delete, storage and cache, slot-pinned turns and their speed."""

import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm.app import create_app
from tests.fakes import SLEEPER, FakeHub, FakeLlama, config

REMOTE = {"X-Forwarded-For": "100.64.0.7"}
FILES = {"q4/tiny.gguf": b"w" * 64, "engram.gguf_file": b"e" * 16}


@pytest.fixture
def env(tmp_path: Path) -> Iterator[tuple[TestClient, FakeLlama, str, Path]]:
    fake = FakeLlama()
    app = create_app(
        config(tmp_path),
        transport=httpx.MockTransport(fake),
        hub_transport=httpx.MockTransport(FakeHub(FILES)),
        command=lambda entry: SLEEPER,
    )
    with TestClient(app) as client:
        token = (tmp_path / ".cache" / "token").read_text().strip()
        yield client, fake, token, tmp_path


def add_tiny(client: TestClient) -> None:
    r = client.post(
        "/admin/models",
        json={
            "name": "tiny",
            "repo": "org/Repo-GGUF",
            "model": "q4/tiny.gguf",
            "shard": "engram.gguf_file",
            "args": ["--temp", "1.0"],
        },
    )
    assert r.status_code == 202, r.text
    for _ in range(100):
        if client.get("/admin/models/tiny").json()["download"]["state"] == "ready":
            return
        time.sleep(0.02)
    raise AssertionError("download never finished")


def test_index_is_public_and_lists_every_route(env) -> None:
    client, _, _, _ = env
    r = client.get("/", headers=REMOTE)
    assert r.status_code == 200
    listed = {(e["method"], e["path"]): e["token"] for e in r.json()["endpoints"]}
    assert listed[("GET", "/")] is False and listed[("GET", "/health")] is False
    for route in [
        ("GET", "/admin/models"),
        ("POST", "/admin/models"),
        ("DELETE", "/admin/models/{name}"),
        ("GET", "/admin/storage"),
        ("DELETE", "/admin/cache"),
        ("GET", "/admin/speed"),
        ("POST", "/v1/messages"),
    ]:
        assert listed[route] is True, route


def test_remote_needs_the_token_local_does_not(env) -> None:
    client, _, token, _ = env
    assert client.get("/admin/status", headers=REMOTE).status_code == 401
    assert client.get("/admin/status", headers={**REMOTE, "x-api-key": "nope"}).status_code == 401
    assert client.get("/admin/status", headers={**REMOTE, "x-api-key": token}).status_code == 200
    assert client.get("/admin/status").status_code == 200


def test_add_download_storage_and_delete(env) -> None:
    client, _, _, root = env
    add_tiny(client)
    model = client.get("/admin/models").json()[0]
    assert model["revision"] == "c0ffee" and model["download"]["total_bytes"] == 80
    assert (root / ".cache" / "models" / "Repo-GGUF" / "q4" / "tiny.gguf").exists()
    assert client.post("/admin/models", json={**model, "model": "q4/tiny.gguf"}).status_code == 409
    usage = client.get("/admin/storage").json()
    assert usage["models"] == [{"name": "tiny", "bytes_on_disk": 80, "shared_bytes": 0}]
    assert client.delete("/admin/models/tiny").json() == {"freed_bytes": 80}
    assert client.get("/admin/models").json() == []
    assert client.delete("/admin/models/tiny").status_code == 404


def test_unknown_file_is_refused(env) -> None:
    client, _, _, _ = env
    r = client.post(
        "/admin/models", json={"name": "x", "repo": "org/Repo-GGUF", "model": "nope.gguf"}
    )
    assert r.status_code == 422


def test_loading_needs_a_downloaded_model(env) -> None:
    client, _, _, _ = env
    assert client.post("/admin/load", json={"model": "tiny"}).status_code == 503


def test_turn_pins_a_slot_saves_and_records_speed(env) -> None:
    client, fake, token, _ = env
    add_tiny(client)
    body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}]}
    headers = {**REMOTE, "Authorization": f"Bearer {token}"}
    r = client.post("/v1/chat/completions", json=body, headers=headers)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "pong"
    assert fake.generations[0]["id_slot"] == 0
    assert fake.calls == [("/slots/0", "erase"), ("/slots/0", "save")]
    status = client.get("/admin/status").json()
    assert status["model"] == "tiny" and status["inflight"] == 0

    fake.calls.clear()  # the next turn of the same conversation finds its slot current
    client.post("/v1/chat/completions", json=body)
    assert fake.calls == [("/slots/0", "save")]

    (group,) = client.get("/admin/speed").json()
    assert group["model"] == "tiny" and group["turns"] == 2 and group["streams"] == 1
    assert group["decode_tokens_per_s"] == 40.0 and group["prompt_tokens_per_s"] == 400.0
    assert group["server"]["args"] == ["--temp", "1.0"]


def test_loaded_model_cannot_be_deleted_and_cache_clears(env) -> None:
    client, _, _, root = env
    add_tiny(client)
    client.post("/admin/load", json={"model": "tiny"})
    assert client.delete("/admin/models/tiny").status_code == 409
    slots = root / ".cache" / "slots"
    (slots / "x.bin").write_bytes(b"s" * 9)
    assert client.get("/admin/storage").json()["cache"]["slot_bytes"] == 9
    assert client.delete("/admin/cache").json() == {"freed_bytes": 9}
    assert client.post("/admin/unload").json()["loaded"] is False


def test_other_paths_pass_through(env) -> None:
    client, _, _, _ = env
    add_tiny(client)
    assert client.get("/v1/models").json() == {"path": "/v1/models"}
