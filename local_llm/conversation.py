"""What llama-server needs from a request: the conversation it continues, and Responses input
in the only shape its parser takes."""

import hashlib
import json
from typing import Any, cast

Json = dict[str, Any]


def conversation_key(body: Json) -> str | None:
    """System prompt and first user message; None for a request with neither."""
    parts: list[str] = []
    if body.get("system"):  # Anthropic Messages keep the system prompt outside the messages
        parts.append(json.dumps(body["system"], sort_keys=True))
    if "messages" in body:
        for m in cast(list[Json], body["messages"]):
            if m.get("role") in ("system", "developer", "user"):
                parts.append(json.dumps(m.get("content"), sort_keys=True))
                if m.get("role") == "user":
                    break
    elif "input" in body:
        if body.get("instructions"):
            parts.append(body["instructions"])
        raw_input = body["input"]
        items: list[Json] = (
            raw_input if isinstance(raw_input, list) else [{"content": raw_input, "role": "user"}]
        )
        for m in items:
            if m.get("role") in ("system", "developer", "user"):
                parts.append(json.dumps(m.get("content"), sort_keys=True))
                if m.get("role") == "user":
                    break
    if not parts:
        return None
    return hashlib.sha256("\x1e".join(parts).encode()).hexdigest()[:32] + ".bin"


def normalize_responses_input(body: Json) -> None:
    """llama-server's Responses endpoint takes message content only as an array of parts;
    opencode sends plain strings, untyped assistant messages, and reasoning items with no
    content at all."""
    if not isinstance(body.get("input"), list):
        return
    kept: list[Json] = []
    for item in cast(list[Json], body["input"]):
        content = item.get("content")
        if "role" in item:
            item.setdefault("type", "message")
        if isinstance(content, str):
            part = "output_text" if item.get("role") == "assistant" else "input_text"
            item["content"] = [{"type": part, "text": content}]
        elif item.get("type") == "reasoning" and not isinstance(content, list):
            continue  # an earlier turn's thinking, echoed back empty: nothing to replay
        kept.append(item)
    body["input"] = kept
