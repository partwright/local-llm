"""Requests and SSE parsing the tests share."""

from __future__ import annotations

import json
import random
from typing import Any

import httpx

Json = dict[str, Any]
DONE = "[DONE]"
DATA = "data: "
VOCAB = ["gradle", "module", "resolve", "cache", "test", "kotlin", "patch", "service"]


def chat(client: httpx.Client, model: str, messages: list[Json], **extra: Any) -> Json:
    r = client.post("/v1/chat/completions", json={"model": model, "messages": messages, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def user(text: str) -> list[Json]:
    return [{"role": "user", "content": text}]


def filler(seed: int, words: int) -> str:
    """Text no template or earlier test shares."""
    rng = random.Random(seed)
    return " ".join(f"{rng.choice(VOCAB)}{rng.randint(0, 9999)}" for _ in range(words))


def reused(reply: Json) -> int:
    """Prompt tokens the server took from its cache: llama.cpp's timings, else OpenAI's usage."""
    timings = reply.get("timings") or {}
    if "cache_n" in timings:
        return int(timings["cache_n"])
    details = (reply.get("usage") or {}).get("prompt_tokens_details") or {}
    return int(details.get("cached_tokens", 0))


def prompt_tokens(reply: Json) -> int:
    return int(reply["usage"]["prompt_tokens"])


def sse_events(raw: str) -> list[str]:
    """The data of each event; fails on a line that is neither data nor blank."""
    assert raw.endswith("\n\n"), "a stream ends with a complete event"
    events = []
    for block in raw.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln and not ln.startswith(":")]
        if not lines:
            continue
        assert all(ln.startswith(DATA) for ln in lines), f"not a data event: {block!r}"
        events.append("\n".join(ln[len(DATA) :] for ln in lines))
    return events


def chunks(events: list[str]) -> list[Json]:
    assert events and events[-1] == DONE, "the stream ends with data: [DONE]"
    return [json.loads(e) for e in events[:-1]]
