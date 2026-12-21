"""OpenAI chat completions: the reply, the stream, load on demand, cancel."""

from __future__ import annotations

import time

import httpx
import pytest

from .chat import DATA, DONE, chat, chunks, sse_events, user

FINISH = {"stop", "length"}
CANCEL_AFTER = 8  # content chunks read before hanging up
LONG_REPLY = 4000  # tokens the cancelled request would have decoded
SETTLE_S = 10.0  # a turn saves its slot to SSD after the reply ends, and is in flight meanwhile
BUSY = 409


def test_chat_reply(client: httpx.Client, model: str) -> None:
    r = chat(client, model, user("Say OK."), max_tokens=16)
    assert r["object"] == "chat.completion"
    [choice] = r["choices"]
    assert choice["message"]["role"] == "assistant"
    assert isinstance(choice["message"]["content"], str)
    assert choice["finish_reason"] in FINISH
    u = r["usage"]
    assert u["prompt_tokens"] > 0 and u["completion_tokens"] > 0
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]


def test_chat_stops_at_max_tokens(client: httpx.Client, model: str) -> None:
    r = chat(client, model, user("Write a long story about a lighthouse."), max_tokens=4)
    assert r["choices"][0]["finish_reason"] == "length"
    assert r["usage"]["completion_tokens"] == 4


def test_chat_stream(client: httpx.Client, model: str) -> None:
    body = {
        "model": model,
        "messages": user("Count from one to ten in words."),
        "max_tokens": 12,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    got = chunks(sse_events(r.text))
    assert {c["object"] for c in got} == {"chat.completion.chunk"}
    assert len({c["id"] for c in got}) == 1, "one id across the stream"
    finishes = [ch["finish_reason"] for c in got for ch in c["choices"] if ch["finish_reason"]]
    assert finishes == ["length"], "one finish_reason, and 12 tokens cannot finish a count"
    # A thinking model (Qwen3.5, the phone's) spends 12 tokens in reasoning_content
    text = "".join(
        (ch["delta"].get("content") or "") + (ch["delta"].get("reasoning_content") or "")
        for c in got
        for ch in c["choices"]
    )
    assert text.strip()
    [usage] = [c["usage"] for c in got if c.get("usage")]
    assert not got[-1]["choices"] and got[-1]["usage"], "usage comes last, with no choices"
    assert usage["completion_tokens"] == 12
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


@pytest.mark.coderote_gap
def test_load_on_demand(client: httpx.Client, model: str) -> None:
    until = time.monotonic() + SETTLE_S
    while (r := client.post("/admin/unload", json={"model": model})).status_code == BUSY:
        assert time.monotonic() < until, r.text
        time.sleep(0.2)
    r.raise_for_status()
    assert model not in client.get("/health").json()["models"]
    chat(client, model, user("Say OK."), max_tokens=4)
    assert model in client.get("/health").json()["models"]


def test_cancel_mid_stream_frees_the_slot(client: httpx.Client, model: str) -> None:
    body = {
        "model": model,
        "messages": user("Write a very long story about a lighthouse keeper."),
        "max_tokens": LONG_REPLY,
        "ignore_eos": True,  # llama.cpp's: decode the whole budget, so only a cancel ends it
        "stream": True,
    }
    seen, first = 0, 0.0
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith(DATA) and line[len(DATA) :] != DONE:
                if seen == 0:
                    first = time.monotonic()
                seen += 1
                if seen > CANCEL_AFTER:
                    break
        rate = CANCEL_AFTER / (time.monotonic() - first)
    # The slot finishing the cancelled reply first would hold this one for the rest of it.
    left_s = (LONG_REPLY - seen) / rate
    t = time.monotonic()
    chat(client, model, user("Say OK."), max_tokens=4)
    waited = time.monotonic() - t
    assert waited < left_s / 2, f"waited {waited:.1f} s; the rest of the reply takes {left_s:.1f}"


@pytest.mark.coderote_gap
def test_cancel_shows_idle_in_status(client: httpx.Client, model: str) -> None:
    body = {
        "model": model,
        "messages": user("Write a very long story."),
        "max_tokens": LONG_REPLY,
        "ignore_eos": True,
        "stream": True,
    }
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        for n, _ in enumerate(r.iter_lines()):
            if n > CANCEL_AFTER:
                break
    until, mine = time.monotonic() + 10, {}
    while time.monotonic() < until:
        [mine] = [s for s in client.get("/admin/status").json() if s["model"] == model]
        if mine["inflight"] == 0 and all(s["state"] == "idle" for s in mine["slots"]):
            return
        time.sleep(0.2)
    pytest.fail(f"still busy 10 s after the cancel: {mine}")
