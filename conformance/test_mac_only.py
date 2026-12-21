"""What only the Mac serves: Anthropic Messages and OpenAI Responses, reshaped for llama-server."""

from __future__ import annotations

import httpx
import pytest

from .chat import user

pytestmark = pytest.mark.mac_only


def test_anthropic_messages(client: httpx.Client, model: str) -> None:
    r = client.post(
        "/v1/messages", json={"model": model, "max_tokens": 16, "messages": user("Say OK.")}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["type"] == "message" and body["role"] == "assistant"
    assert any(c["type"] == "text" for c in body["content"])
    assert body["stop_reason"] in {"end_turn", "max_tokens"}
    assert body["usage"]["input_tokens"] > 0 and body["usage"]["output_tokens"] > 0


def test_anthropic_messages_stream(client: httpx.Client, model: str) -> None:
    body = {"model": model, "max_tokens": 8, "messages": user("Say OK."), "stream": True}
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200, r.text
    names = [ln[len("event: ") :] for ln in r.text.splitlines() if ln.startswith("event: ")]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    assert "content_block_delta" in names


def test_responses(client: httpx.Client, model: str) -> None:
    r = client.post(
        "/v1/responses", json={"model": model, "input": "Say OK.", "max_output_tokens": 16}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "response"
    texts = [
        c["text"]
        for item in body["output"]
        if item["type"] == "message"
        for c in item["content"]
        if c["type"] == "output_text"
    ]
    assert texts and all(isinstance(t, str) for t in texts)


def test_responses_stream(client: httpx.Client, model: str) -> None:
    body = {"model": model, "input": "Say OK.", "max_output_tokens": 8, "stream": True}
    r = client.post("/v1/responses", json=body)
    assert r.status_code == 200, r.text
    names = [ln[len("event: ") :] for ln in r.text.splitlines() if ln.startswith("event: ")]
    assert names[0] == "response.created" and names[-1] == "response.completed"
