"""The HTTP surface against a fake llama-server: public index, token rule, slot-pinned turns,
admin endpoints."""

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm.app import create_app
from local_llm.config import Config

REMOTE = {"X-Forwarded-For": "100.64.0.7"}


class FakeLlama:
    """Records what the proxy asks of llama-server."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.generations: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path.startswith("/slots/"):
            action = request.url.params["action"]
            self.calls.append((path, action))
            return httpx.Response(200, json={"n_saved": 7, "n_restored": 7})
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            self.generations.append(body)
            assert "authorization" not in request.headers  # the token stays with the proxy
            return httpx.Response(200, json={"choices": [{"message": {"content": "pong"}}]})
        return httpx.Response(200, json={"path": path})


@pytest.fixture
def setup(tmp_path: Path) -> tuple[TestClient, FakeLlama, str]:
    (tmp_path / ".cache" / "models" / "m").mkdir(parents=True)
    (tmp_path / ".cache" / "models" / "m" / "w.gguf").write_bytes(b"x" * 5)
    (tmp_path / ".cache" / "slots").mkdir()
    cfg = Config(
        root=tmp_path,
        host="127.0.0.1",
        port=0,
        slot_cache_gb=1,
        upstream="http://llama",
        quant="q4",
        slots=2,
        idle_unload_s=900,
        env={},
    )
    fake = FakeLlama()
    app = create_app(
        cfg,
        transport=httpx.MockTransport(fake),
        command=lambda quant: [sys.executable, "-c", "import time; time.sleep(3600)"],
    )
    with TestClient(app) as client:
        yield client, fake, (tmp_path / ".cache" / "token").read_text().strip()


def test_index_is_public_and_lists_every_route(setup) -> None:
    client, _, _ = setup
    r = client.get("/", headers=REMOTE)
    assert r.status_code == 200
    listed = {(e["method"], e["path"]): e["token"] for e in r.json()["endpoints"]}
    assert listed[("GET", "/")] is False
    assert listed[("GET", "/health")] is False
    assert listed[("GET", "/admin/models")] is True
    assert listed[("POST", "/v1/messages")] is True
    assert client.get("/openapi.json", headers=REMOTE).status_code == 200


def test_remote_needs_the_token_local_does_not(setup) -> None:
    client, _, token = setup
    assert client.get("/admin/status", headers=REMOTE).status_code == 401
    bad = {**REMOTE, "Authorization": "Bearer nope"}
    assert client.get("/admin/status", headers=bad).status_code == 401
    good = {**REMOTE, "x-api-key": token}
    assert client.get("/admin/status", headers=good).status_code == 200
    assert client.get("/admin/status").status_code == 200


def test_health_never_loads(setup) -> None:
    client, _, _ = setup
    assert client.get("/health").json() == {"status": "ok", "loaded": False}


def test_turn_loads_pins_a_slot_and_saves(setup) -> None:
    client, fake, token = setup
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    headers = {**REMOTE, "Authorization": f"Bearer {token}"}
    r = client.post("/v1/chat/completions", json=body, headers=headers)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "pong"
    assert fake.generations[0]["id_slot"] == 0
    assert fake.calls == [("/slots/0", "erase"), ("/slots/0", "save")]
    status = client.get("/admin/status").json()
    assert status["loaded"] and status["inflight"] == 0

    fake.calls.clear()  # the next turn of the same conversation finds its slot current
    client.post("/v1/chat/completions", json=body)
    assert fake.calls == [("/slots/0", "save")]


def test_models_and_unload(setup) -> None:
    client, _, _ = setup
    assert client.get("/admin/models").json() == {
        "models": [{"path": "m/w.gguf", "bytes": 5, "loaded": False}]
    }
    client.post("/admin/load", json={})
    assert client.get("/admin/status").json()["loaded"]
    assert client.post("/admin/unload").json()["loaded"] is False


def test_other_paths_pass_through(setup) -> None:
    client, _, _ = setup
    assert client.get("/v1/models").json() == {"path": "/v1/models"}
