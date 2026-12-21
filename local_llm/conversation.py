"""What llama-server needs from a request: the conversation it continues, and Responses input
in the only shape its parser takes."""

import hashlib
import json
from typing import Any, cast

Json = dict[str, Any]


def key_parts(body: Json) -> list[Any]:
    """What identifies a conversation: system prompt and first user message, in order."""
    parts: list[Any] = []
    if body.get("system"):  # Anthropic Messages keep the system prompt outside the messages
        parts.append(body["system"])
    if "messages" in body:
        for m in cast(list[Json], body["messages"]):
            if m.get("role") in ("system", "developer", "user"):
                parts.append(m.get("content"))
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
                parts.append(m.get("content"))
                if m.get("role") == "user":
                    break
    return parts


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def conversation_key(body: Json) -> str | None:
    """None for a request with neither a system prompt nor a user message."""
    parts = key_parts(body)
    if not parts:
        return None
    joined = "\x1e".join(json.dumps(p, sort_keys=True) for p in parts)
    return hashlib.sha256(joined.encode()).hexdigest()[:32] + ".bin"


def continues(body: Json) -> bool:
    """The request carries an earlier reply: Chat or Anthropic messages, or Responses items."""
    items = body.get("messages") or body.get("input")
    if not isinstance(items, list):
        return False
    return any(
        isinstance(m, dict) and (m.get("role") == "assistant" or m.get("type") == "function_call")
        for m in items
    )


def key_trace(body: Json) -> str:
    """Six hex digits per block of each key part, `*` where it carries cache_control: two turns
    of one conversation with different keys show which block moved."""

    def block(b: Any) -> str:
        mark = "*" if isinstance(b, dict) and "cache_control" in b else ""
        return _digest(b)[:6] + mark

    return " | ".join(
        ",".join(block(b) for b in p) if isinstance(p, list) else block(p) for p in key_parts(body)
    )


def map_effort(body: Json, table: dict[str, str]) -> tuple[str, str] | None:
    """Rename the effort a client asked for to one the model's chat template knows, in each API's
    own field; returns (asked, sent) when it renamed one."""
    holders: list[tuple[Json, str]] = [(body, "reasoning_effort")]
    for outer, inner in (("output_config", "effort"), ("reasoning", "effort")):
        if isinstance(body.get(outer), dict):
            holders.append((body[outer], inner))
    for holder, field in holders:
        asked = holder.get(field)
        if isinstance(asked, str) and asked in table:
            holder[field] = table[asked]
            return asked, table[asked]
    return None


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


def flatten_tool_references(body: Json) -> int:
    """Claude Code answers its ToolSearch with `tool_reference` parts, which Anthropic's API
    expands into the tool; llama-server hands them to the chat template, which raises on any part
    but text and media. The client already lists the loaded tool in `tools`, so a line naming it
    loses nothing; returns how many parts it replaced."""
    replaced = 0
    for message in body.get("messages") or []:
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            parts = block.get("content") if isinstance(block, dict) else None
            if not isinstance(parts, list):
                continue
            for i, part in enumerate(parts):
                if isinstance(part, dict) and part.get("type") == "tool_reference":
                    parts[i] = {"type": "text", "text": f"Tool {part.get('tool_name')} loaded."}
                    replaced += 1
    return replaced
