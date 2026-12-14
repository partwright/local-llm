"""What llama-server needs from a request: the conversation it continues, and Responses input
in the only shape its parser takes."""

import hashlib
import json
from typing import Any, cast

Json = dict[str, Any]
PREFIX_CHUNK = 1024  # chars a prefix hash covers; finer only costs hashing


def _text(content: Any) -> str:
    """Text of a content field, whatever its shape; cache_control and block types left out."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            _text(b.get("text", "")) if isinstance(b, dict) else _text(b) for b in content
        )
    return ""


def _cut(content: Any, n: int) -> Any:
    """The first n characters of a content field's text, in its own shape."""
    if isinstance(content, str):
        return content[:n]
    kept: list[Any] = []
    for b in content if isinstance(content, list) else []:
        text = _text(b.get("text", "")) if isinstance(b, dict) else _text(b)
        if n <= 0:
            break
        if isinstance(b, dict):
            kept.append({**b, "text": text[:n]})
        else:
            kept.append(text[:n])
        n -= len(text)
    return kept


def cut_prefix(body: Json, chars: int) -> Json | None:
    """A request whose prompt ends `chars` into the leading text, inside the system prompt, so
    the server's checkpoint at its end lies in what conversations share; None when the cut falls
    in the tools, which cannot be cut."""
    tools_len = len(_tools_json(body)) + 1
    system_chars = chars - tools_len
    if system_chars <= 0:
        return None
    probe = {k: v for k, v in body.items() if k not in ("id_slot", "stream")}
    if body.get("system"):
        probe["system"] = _cut(body["system"], system_chars)
        probe["messages"] = [{"role": "user", "content": "."}]
        probe["max_tokens"] = 1
    elif body.get("messages") and cast(Json, body["messages"][0]).get("role") == "system":
        first = cast(Json, body["messages"][0])
        probe["messages"] = [
            {**first, "content": _cut(first.get("content"), system_chars)},
            {"role": "user", "content": "."},
        ]
        probe["max_tokens"] = 1
    else:
        return None  # Responses instructions: no client of ours repeats them yet
    return probe


def _tools_json(body: Json) -> str:
    tools = [{k: v for k, v in t.items() if k != "cache_control"} for t in body.get("tools") or []]
    return json.dumps(tools, sort_keys=True)


def prefix_chain(body: Json) -> list[str]:
    """Chained hashes of whole chunks of the leading text, in the order Qwen's template renders it:
    tools, system prompt, first user message. Two conversations sharing n leading hashes share at
    least n chunks of prompt."""
    lead = [_tools_json(body), _text(body.get("system"))]
    lead.append(_text(body.get("instructions")))
    for m in cast(list[Json], body.get("messages") or body.get("input") or []):
        if not isinstance(m, dict):
            continue
        lead.append(_text(m.get("content")))
        if m.get("role") == "user":
            break
    text = "\x1e".join(lead)
    chain: list[str] = []
    h = hashlib.sha256()
    for start in range(0, len(text) - PREFIX_CHUNK + 1, PREFIX_CHUNK):
        h.update(text[start : start + PREFIX_CHUNK].encode())
        chain.append(h.copy().hexdigest()[:12])
    return chain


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
