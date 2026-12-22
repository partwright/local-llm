"""The HTTP surface against fake llama-server and Hugging Face: public index, token rule,
model add and delete, storage and cache, slot-pinned turns and their speed."""

import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm.app import create_app
from local_llm.budget import Fixed
from local_llm.plugins import Plugins
from local_llm.prefixes import LEAD_FILE, LastSpecial
from local_llm.prompt import BILLING, NOTE_MARK
from local_llm.registry import Cutoff, Registry
from tests.fakes import FakeEngine, FakeHub, FakeLlama, config

REMOTE = {"X-Forwarded-For": "100.64.0.7"}
FILES = {"q4/tiny.gguf": b"w" * 64, "engram.gguf_file": b"e" * 16, "mmproj.gguf": b"v" * 8}


@pytest.fixture
def env(tmp_path: Path) -> Iterator[tuple[TestClient, FakeLlama, str, Path]]:
    fake = FakeLlama(tmp_path / ".cache" / "slots" / "tiny")
    app = create_app(
        config(tmp_path),
        transport=httpx.MockTransport(fake),
        hub_transport=httpx.MockTransport(FakeHub(FILES)),
        plugins=Plugins(engine=FakeEngine()),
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
        ("GET", "/v1/models"),
        ("POST", "/v1/messages"),
        ("POST", "/claude/v1/messages"),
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
    assert model["capabilities"] == ["text"]
    assert (root / ".cache" / "models" / "Repo-GGUF" / "q4" / "tiny.gguf").exists()
    assert client.post("/admin/models", json={**model, "model": "q4/tiny.gguf"}).status_code == 409
    usage = client.get("/admin/storage").json()
    assert usage["models"] == [{"name": "tiny", "bytes_on_disk": 80, "shared_bytes": 0}]
    assert client.delete("/admin/models/tiny").json() == {"freed_bytes": 80}
    assert client.get("/admin/models").json() == []
    assert client.delete("/admin/models/tiny").status_code == 404


def test_adding_a_model_estimates_its_memory_and_warns(tmp_path: Path) -> None:
    from dataclasses import replace

    from tests.test_fit import QWEN4, gguf

    files = {"big.gguf": gguf(QWEN4) + b"w" * 64}
    cfg = replace(config(tmp_path), ctx_per_slot=131072)
    app = create_app(
        cfg,
        plugins=Plugins(budget=Fixed(gb=1), engine=FakeEngine()),
        transport=httpx.MockTransport(FakeLlama()),
        hub_transport=httpx.MockTransport(FakeHub(files)),
    )
    with TestClient(app) as client:
        r = client.post(
            "/admin/models", json={"name": "big", "repo": "org/Repo-GGUF", "model": "big.gguf"}
        )
        assert r.status_code == 202
        fit = r.json()["fit"]
        assert fit["kv_gb"] == 2.66 and fit["budget_gb"] == 1.0
        assert "1.0 GiB memory budget" in fit["warning"]
        assert client.get("/admin/models/big").json()["fit"] is None  # on addition only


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
    (status,) = client.get("/admin/status").json()
    assert status["model"] == "tiny" and status["inflight"] == 0 and status["queue"] == []
    assert [(s["id"], s["state"]) for s in status["slots"]] == [(0, "idle"), (1, "idle")]

    fake.calls.clear()  # the next turn of the same conversation finds its slot current
    client.post("/v1/chat/completions", json=body)
    assert fake.calls == [("/slots/0", "save")]

    (group,) = client.get("/admin/speed").json()
    assert group["model"] == "tiny" and group["turns"] == 2 and group["streams"] == 1
    assert group["decode_tokens_per_s"] == 40.0 and group["prompt_tokens_per_s"] == 400.0
    assert group["server"]["args"] == ["--temp", "1.0"]


def wait_for(predicate) -> None:
    for _ in range(100):
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("never happened")


def test_first_conversation_saves_its_lead_and_the_next_starts_from_it(env) -> None:
    client, fake, _, root = env
    add_tiny(client)
    tools = [{"type": "function", "function": {"name": "Read", "description": "d" * 3000}}]
    system = {"role": "system", "content": "rules " * 600}

    def chat(question: str) -> None:
        messages = [system, {"role": "user", "content": question}]
        client.post("/v1/chat/completions", json={"tools": tools, "messages": messages})
        client.post("/admin/unload")  # slots forget what they hold: every start is a restore

    chat("first")
    (prefix,) = (root / ".cache" / "slots" / "tiny").glob("prefix-*.bin")
    assert [a for _, a in fake.calls] == ["erase", "prefill", "save", "save"]
    (read,) = fake.prefills
    assert read.endswith("<|im_end|>\n") and fake.renders[-1].startswith(read)
    assert "first" not in read and "rules" in read

    fake.calls.clear()
    chat("second")
    assert [a for _, a in fake.calls] == ["restore", "save"]
    assert fake.restored[-1] == prefix.name and len(fake.prefills) == 1


def test_third_conversation_starts_from_the_prefix_two_parted_at(env) -> None:
    client, fake, _, root = env
    add_tiny(client)

    def chat(session: str) -> None:
        system = {
            "role": "system",
            "content": "rules " * 600 + "\n<env>\n" + "shared " * 300 + session + " more" * 300,
        }
        client.post(
            "/v1/chat/completions",
            json={"messages": [system, {"role": "user", "content": session}]},
        )
        client.post("/admin/unload")

    chat("first")  # saves its whole lead
    chat("second")  # parts from it inside the system prompt: a snapshot of what they share
    wait_for(lambda: len(fake.prefills) == 2)
    shared = fake.prefills[-1]
    assert shared.endswith("rules \n") and fake.renders[-1].startswith(shared)
    wait_for(lambda: len(list((root / ".cache" / "slots" / "tiny").glob("prefix-*.bin"))) == 2)
    fake.calls.clear()
    chat("third")
    assert [a for _, a in fake.calls][:2] == ["restore", "save"]
    assert fake.renders[-1].startswith(shared) and len(fake.prefills) == 2
    snapshot = fake.restored[-1]
    assert (
        snapshot.startswith("prefix-") and (root / ".cache" / "slots" / "tiny" / snapshot).exists()
    )


def test_last_special_keeps_one_lead_a_model_and_a_resumed_one_never_replaces_it(
    tmp_path: Path,
) -> None:
    fake = FakeLlama(tmp_path / ".cache" / "slots" / "tiny")
    app = create_app(
        config(tmp_path),
        transport=httpx.MockTransport(fake),
        hub_transport=httpx.MockTransport(FakeHub(FILES)),
        plugins=Plugins(engine=FakeEngine(), prefix=LastSpecial()),
    )
    folder = tmp_path / ".cache" / "slots" / "tiny"
    with TestClient(app) as client:
        add_tiny(client)

        def chat(system: str, *turns: dict) -> list[str]:
            fake.calls.clear()
            messages = [{"role": "system", "content": system}, *turns]
            client.post("/v1/chat/completions", json={"messages": messages})
            client.post("/admin/unload")
            return [a for _, a in fake.calls]

        ask = {"role": "user", "content": "q"}
        assert chat("short rules", ask) == ["erase", "prefill", "save", "save"]  # no minimum
        assert chat("short rules", {"role": "user", "content": "other"}) == ["restore", "save"]
        assert fake.restored == [LEAD_FILE]
        assert chat("new rules", ask) == ["erase", "prefill", "save", "save"]
        assert "new rules" in fake.prefills[-1]
        assert {p.name for p in folder.glob("lead.bin*")} == {"lead.bin", "lead.bin.prefix"}
        resumed = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, ask]
        assert chat("short rules", *resumed) == ["erase", "save"]
        assert len(fake.prefills) == 2


def test_cutoff_set_per_model_survives_a_restart(env) -> None:
    client, _, _, root = env
    add_tiny(client)
    assert client.get("/admin/models/tiny").json()["cutoff"] is None
    cutoff = {"earliest": "2025-08", "latest": "2026-11", "basis": "estimate"}
    r = client.patch("/admin/models/tiny", json={"cutoff": cutoff})
    assert r.status_code == 200 and r.json()["cutoff"] == cutoff
    bad = {**cutoff, "latest": "2026-13"}
    assert client.patch("/admin/models/tiny", json={"cutoff": bad}).status_code == 422
    again = Registry(root / ".cache" / "models.json").get("tiny")
    assert again.cutoff == Cutoff(**cutoff)


def test_effort_set_per_model_reaches_the_server_renamed(env) -> None:
    client, fake, _, root = env
    add_tiny(client)
    r = client.patch("/admin/models/tiny", json={"effort": {"medium": "high"}})
    assert r.status_code == 200 and r.json()["effort"] == {"medium": "high"}
    assert client.patch("/admin/models/nope", json={"effort": {}}).status_code == 404
    body = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"}
    client.post("/v1/chat/completions", json=body)
    assert fake.generations[-1]["reasoning_effort"] == "high"
    assert '"medium": "high"' in (root / ".cache" / "models.json").read_text()


def test_flags_set_per_model_reach_its_next_load(tmp_path: Path) -> None:
    engine = FakeEngine()

    app = create_app(
        config(tmp_path),
        transport=httpx.MockTransport(FakeLlama()),
        hub_transport=httpx.MockTransport(FakeHub(FILES)),
        plugins=Plugins(engine=engine),
    )
    with TestClient(app) as client:
        add_tiny(client)
        r = client.patch("/admin/models/tiny", json={"args": ["--ctx-checkpoints", "4"]})
        assert r.status_code == 200 and r.json()["args"] == ["--ctx-checkpoints", "4"]
        client.post("/admin/load", json={"model": "tiny"})
        assert [e.args for e, _ in engine.started] == [["--ctx-checkpoints", "4"]]


def test_loaded_model_cannot_be_deleted_and_cache_clears(env) -> None:
    client, _, _, root = env
    add_tiny(client)
    client.post("/admin/load", json={"model": "tiny"})
    assert client.delete("/admin/models/tiny").status_code == 409
    slots = root / ".cache" / "slots"
    (slots / "x.bin").write_bytes(b"s" * 9)
    assert client.get("/admin/storage").json()["cache"]["slot_bytes"] == 9
    assert client.delete("/admin/cache").json() == {"freed_bytes": 9}
    assert [m["loaded"] for m in client.post("/admin/unload").json()] == [False]


def test_other_paths_pass_through(env) -> None:
    client, _, _, _ = env
    add_tiny(client)
    assert client.get("/v1/embeddings").json() == {"path": "/v1/embeddings"}


def test_models_endpoint_lists_the_registry_without_loading(env) -> None:
    client, _, _, _ = env
    add_tiny(client)
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json() == {
        "object": "list",
        "data": [{"id": "tiny", "object": "model", "owned_by": "local-llm"}],
    }
    assert client.get("/admin/status").json() == []  # a listing loads nothing
    assert client.get("/v1/models", headers=REMOTE).status_code == 401


def test_unknown_model_gets_404_with_the_known_names(env) -> None:
    client, fake, _, _ = env
    add_tiny(client)
    body = {"model": "nope", "messages": [{"role": "user", "content": "hi"}]}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 404
    error = r.json()["error"]
    assert error["code"] == "model_not_found" and error["models"] == ["tiny"]
    assert "nope" in error["message"] and "tiny" in error["message"]
    assert fake.generations == []
    assert client.get("/admin/status").json() == []  # a wrong name loads nothing


def test_unknown_model_with_an_empty_registry(env) -> None:
    client, _, _, _ = env
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": []})
    assert r.status_code == 404
    assert r.json()["error"]["models"] == []


def test_anthropic_clients_keep_their_own_model_names(env) -> None:
    client, fake, _, _ = env
    add_tiny(client)
    body = {
        "model": "claude-sonnet-5-5",
        "max_tokens": 9,
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert client.post("/v1/messages", json=body).status_code == 200
    assert client.post("/claude/v1/messages", json=body).status_code == 200
    assert len(fake.generations) == 2


def test_claude_route_sends_tool_references_as_text(env) -> None:
    client, fake, _, _ = env
    add_tiny(client)
    reference = {"type": "tool_reference", "tool_name": "web_fetch"}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": [reference]}
    body = {"max_tokens": 9, "messages": [{"role": "user", "content": [result]}]}
    assert client.post("/claude/v1/messages", json=body).status_code == 200
    sent = fake.generations[-1]["messages"][0]["content"][0]["content"]
    assert sent == [{"type": "text", "text": "Tool web_fetch loaded."}]
    assert client.get("/claude/v1/models").json() == {"path": "/v1/models"}


def test_projector_added_later_downloads_and_reaches_the_command(env) -> None:
    client, _, _, root = env
    add_tiny(client)
    r = client.patch("/admin/models/tiny", json={"projector": "mmproj.gguf"})
    assert r.status_code == 200 and r.json()["capabilities"] == ["text", "vision"]
    for _ in range(100):
        if client.get("/admin/models/tiny").json()["download"]["state"] == "ready":
            break
        time.sleep(0.02)
    model = client.get("/admin/models/tiny").json()
    assert model["download"]["total_bytes"] == 88 and model["effort"] == {}
    assert (root / ".cache" / "models" / "Repo-GGUF" / "mmproj.gguf").exists()
    assert client.patch("/admin/models/tiny", json={"projector": "nope.gguf"}).status_code == 422


def test_claude_route_rewrites_the_prompt_and_reports_drift_once(env) -> None:
    client, fake, _, root = env
    add_tiny(client)
    header = f"{BILLING} cc_version=2.1.9999.abc; cc_entrypoint=local-agent;"
    system = [
        {"type": "text", "text": header},
        {"type": "text", "text": "<refusal_handling>\nno\n</refusal_handling>\n"},
    ]
    user = {"role": "user", "content": "hi"}
    r = client.post("/claude/v1/messages", json={"system": system, "messages": [user]})
    sent = fake.generations[-1]
    assert sent["system"] == [
        {"type": "text", "text": "<refusal_handling>\nno\n</refusal_handling>\n"}
    ]
    note = r.json()["content"][-1]["text"]
    assert note.startswith(NOTE_MARK) and "copied from `2.1.345`" in note
    assert (root / ".cache" / "prompt_rules" / "local-agent" / "2.1.9999.toml").exists()

    said = {
        "role": "assistant",
        "content": [{"type": "text", "text": "hello"}, r.json()["content"][-1]],
    }
    body = {"system": system, "messages": [user, said, {"role": "user", "content": "again"}]}
    r = client.post("/claude/v1/messages", json=body)
    assert "content" not in r.json()  # no note past the first turn
    assert fake.generations[-1]["messages"][1]["content"] == [{"type": "text", "text": "hello"}]
    (stats,) = client.get("/admin/prompt").json()
    assert stats["rules"] == "local-agent/2.1.9999" and stats["requests"] == 2
    assert stats["drifted"] == 2 and stats["drifting"] and stats["last_report"].endswith(".md")


def add_named(client: TestClient, name: str) -> None:
    r = client.post(
        "/admin/models", json={"name": name, "repo": "org/Repo-GGUF", "model": "q4/tiny.gguf"}
    )
    assert r.status_code == 202, r.text
    wait_for(lambda: client.get(f"/admin/models/{name}").json()["download"]["state"] == "ready")


def test_each_named_model_runs_beside_a_kept_one(tmp_path: Path) -> None:
    fake = FakeLlama()
    cfg = replace(config(tmp_path), models={"kept": {"keep_loaded": True, "slots": 1}})

    engine = FakeEngine()

    app = create_app(
        cfg,
        transport=httpx.MockTransport(fake),
        hub_transport=httpx.MockTransport(FakeHub(FILES)),
        plugins=Plugins(engine=engine),
        reap_every_s=0.05,
    )
    with TestClient(app) as client:
        for name in ("kept", "tiny", "small"):
            add_named(client, name)
        wait_for(lambda: client.get("/health").json()["models"] == ["kept"])
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        assert (
            client.post("/v1/chat/completions", json={**chat, "model": "tiny"}).status_code == 200
        )
        assert sorted(client.get("/health").json()["models"]) == ["kept", "tiny"]
        assert client.get("/health").json()["loaded"] is True  # the default model is up
        # Another model not kept replaces the first, never the kept one.
        assert (
            client.post("/v1/chat/completions", json={**chat, "model": "small"}).status_code == 200
        )
        assert sorted(client.get("/health").json()["models"]) == ["kept", "small"]
        assert client.get("/health").json()["loaded"] is False
        ports = {e.name: port for e, port in engine.started}
        assert len(set(ports.values())) == 3
        status = {m["model"]: m for m in client.get("/admin/status").json()}
        assert status["kept"]["kept"] is True and len(status["kept"]["slots"]) == 1
        # A kept model unloaded by hand comes back outside an unload window.
        client.post("/admin/unload", json={"model": "kept"})
        wait_for(lambda: "kept" in client.get("/health").json()["models"])
        r = client.post("/v1/chat/completions", json={**chat, "model": "nope"})
        assert r.status_code == 404 and sorted(r.json()["error"]["loaded"]) == ["kept", "small"]


def test_a_model_kept_through_the_api_loads_stays_and_outlives_a_restart(tmp_path: Path) -> None:
    def app() -> Any:
        return create_app(
            replace(config(tmp_path), models={"tiny": {"idle_unload_minutes": 0.001}}),
            transport=httpx.MockTransport(FakeLlama()),
            hub_transport=httpx.MockTransport(FakeHub(FILES)),
            plugins=Plugins(engine=FakeEngine()),
            reap_every_s=0.05,
        )

    with TestClient(app()) as client:
        add_named(client, "tiny")
        assert client.put("/admin/models/nope/keep", json={"keep": True}).status_code == 404
        r = client.put("/admin/models/tiny/keep", json={"keep": True})
        assert r.status_code == 200 and r.json()["kept"] and r.json()["loaded"]
        time.sleep(0.3)  # past its idle time: still up
        assert client.get("/health").json()["models"] == ["tiny"]
    with TestClient(app()) as client:  # the choice is in the state directory
        wait_for(lambda: client.get("/health").json()["models"] == ["tiny"])
        assert client.put("/admin/models/tiny/keep", json={"keep": False}).json()["kept"] is False
        wait_for(lambda: client.get("/health").json()["models"] == [])
