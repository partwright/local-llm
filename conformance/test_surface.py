"""Routes that answer without generating: health, the model list, refusals, status."""

from __future__ import annotations

import httpx
import pytest

from .chat import user

REMOTE = {"X-Forwarded-For": "100.64.0.1"}  # what tailscale serve adds: the caller is remote


def test_health_ok(client: httpx.Client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.coderote_gap
def test_health_lists_loaded_models(client: httpx.Client) -> None:
    body = client.get("/health").json()
    assert isinstance(body["loaded"], bool)
    assert isinstance(body["models"], list)


def test_models_lists_the_model(client: httpx.Client, model: str) -> None:
    r = client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    ids = [m["id"] for m in body["data"]]
    assert all(isinstance(i, str) for i in ids)
    assert model in ids
    assert all(m["object"] == "model" for m in body["data"])


@pytest.mark.coderote_gap
def test_unknown_model_is_404_before_loading(client: httpx.Client) -> None:
    r = client.post(
        "/v1/chat/completions",
        json={"model": "no-such-model-conformance", "messages": user("hi"), "max_tokens": 1},
    )
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "model_not_found"
    assert err["type"] == "invalid_request_error"
    assert "no-such-model-conformance" in err["message"]
    assert isinstance(err["models"], list) and isinstance(err["loaded"], list)


@pytest.mark.coderote_gap
@pytest.mark.parametrize("path", ["/v1/models", "/admin/status"])
def test_remote_caller_without_token_is_refused(path: str, base_url: str) -> None:
    for headers in (REMOTE, {**REMOTE, "Authorization": "Bearer wrong-token"}):
        r = httpx.get(base_url + path, headers=headers, timeout=30)
        assert r.status_code == 401, (headers, r.text)


def test_remote_caller_with_token_is_served(base_url: str, token: str) -> None:
    if not token:
        pytest.skip("no --token")
    r = httpx.get(
        base_url + "/v1/models",
        headers={**REMOTE, "Authorization": f"Bearer {token}"},
        timeout=30,
    )
    assert r.status_code == 200


def test_health_needs_no_token(base_url: str) -> None:
    r = httpx.get(base_url + "/health", headers=REMOTE, timeout=30)
    assert r.status_code == 200


@pytest.mark.coderote_gap
def test_index_lists_endpoints(client: httpx.Client) -> None:
    body = client.get("/").json()
    paths = {(e["method"], e["path"]) for e in body["endpoints"]}
    assert ("POST", "/v1/chat/completions") in paths
    assert ("GET", "/health") in paths


@pytest.mark.coderote_gap
def test_admin_status_shape(client: httpx.Client, model: str) -> None:
    client.post("/admin/load", json={"model": model}).raise_for_status()
    r = client.get("/admin/status")
    assert r.status_code == 200
    [mine] = [s for s in r.json() if s["model"] == model]
    assert mine["loaded"] is True
    assert isinstance(mine["inflight"], int) and isinstance(mine["idle_s"], int)
    assert isinstance(mine["queue"], list)
    assert mine["slots"], "a loaded model lists its slots"
    for slot in mine["slots"]:
        assert isinstance(slot["id"], int)
        assert slot["state"] in {"idle", "restoring", "queued", "prefilling", "decoding", "saving"}
