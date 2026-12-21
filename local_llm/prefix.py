"""What conversations share before they part, and its exact rendered text: the leading part of a
request in the Chat Completions shape llama-server renders, hashed along the way, and cut at a
line that starts with a tag so it tokenizes as the full prompt does (docs/design.md)."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Protocol, cast

log = logging.getLogger(__name__)
Json = dict[str, Any]
PREFIX_CHUNK = 1024  # chars between chain entries; finer only costs hashing
SENTINELS = ("A", "B")  # two endings that part at their first character
BOUNDARY = "\n<"  # a line starting with a tag: a turn's special token, or an XML section
TRIES = 4  # boundaries checked from the end before giving up
CONTEXT = 256, 64  # chars around a boundary tokenized to check it holds
CHAT, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/messages", "/v1/responses"
LEAD_ROLES = ("system", "developer")
BILLING = "x-anthropic-billing-header:"  # llama-server masks its per-request cch stamp


class Upstream(Protocol):
    async def post_json(self, path: str, body: Json) -> Json | None: ...


def _text(content: Any) -> str:
    """Text of a content field, whatever its shape; cache_control and block types left out."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            _text(b.get("text", "")) if isinstance(b, dict) else _text(b) for b in content
        )
    return ""


def _system(system: Any) -> str:
    """Anthropic's system prompt as llama-server joins it, the billing stamp masked as it does."""
    blocks = [system] if isinstance(system, str) else system if isinstance(system, list) else []
    joined = ""
    for b in blocks:
        text = b if isinstance(b, str) else b.get("text", "") if b.get("type") == "text" else ""
        at = text.find("cch=", len(BILLING)) if text.startswith(BILLING) else -1
        if at >= 0 and text[at + 9 : at + 10] == ";":
            text = text[: at + 4] + "fffff" + text[at + 9 :]
        joined += text
    return joined


def _effort(body: Json) -> Any:
    for outer in ("output_config", "reasoning"):
        if isinstance(body.get(outer), dict) and "effort" in body[outer]:
            return body[outer]["effort"]
    return body.get("reasoning_effort")


def _tool(t: Json) -> Json | None:
    """A tool as llama-server parses it: name, description, parameters; the rest never renders."""
    if "input_schema" in t or ("name" in t and "type" not in t):  # Anthropic
        fn = {"name": t.get("name", ""), "description": t.get("description", ""),
              "parameters": t.get("input_schema", {})}  # fmt: skip
    elif t.get("type") == "function" and isinstance(t.get("function"), dict):  # Chat
        fn = t["function"]
    elif t.get("type") == "function":  # Responses: the function's fields at the top
        fn = t
    else:
        return None  # Responses' built-in tools: llama-server skips them
    keep = {k: fn[k] for k in ("name", "description", "parameters") if k in fn}
    return {"type": "function", "function": keep}


@dataclass(frozen=True)
class Lead:
    """A request's leading part: what the chat template renders before the first user turn."""

    params: Json  # template inputs besides the messages
    tools: list[Json]
    messages: list[Json]  # system and developer messages, Chat-shaped
    user: str  # the first user message's text: chained too, never rendered

    def parts(self) -> list[str]:
        """Texts in the order the template renders them, the first user message last."""
        return [
            json.dumps(self.params, sort_keys=True),
            json.dumps(self.tools, sort_keys=True),
            *(_text(m.get("content")) for m in self.messages),
            self.user,
        ]


def lead_of(path: str, body: Json) -> Lead | None:
    """The leading part of a generation request, converted as llama-server converts its API;
    None for a path with no chat template."""
    params: Json = {}
    effort = _effort(body)
    if effort is not None:
        params["reasoning_effort"] = effort
    if body.get("chat_template_kwargs"):
        params["chat_template_kwargs"] = body["chat_template_kwargs"]
    raw_tools = cast(list[Json], body.get("tools") or [])
    tools = [t for t in (_tool(x) for x in raw_tools if isinstance(x, dict)) if t]
    messages: list[Json] = []
    if path == MESSAGES:
        if body.get("system") is not None:
            messages.append({"role": "system", "content": _system(body["system"])})
        items = cast(list[Json], body.get("messages") or [])
    elif path == CHAT:
        items = cast(list[Json], body.get("messages") or [])
    elif path == RESPONSES:
        if "instructions" in body:
            messages.append({"role": "system", "content": body.get("instructions") or ""})
        raw = body.get("input")
        items = raw if isinstance(raw, list) else [{"role": "user", "content": raw}]
    else:
        return None
    user = ""
    for m in items:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user":
            user = _text(m.get("content"))
            break
        if m.get("role") not in LEAD_ROLES:
            break
        content = m.get("content")
        if path == RESPONSES and isinstance(content, list):
            content = [{"type": "text", "text": _text(p.get("text", ""))} for p in content]
        messages.append({"role": m["role"], "content": content})
    return Lead(params, tools, messages, user)


@dataclass(frozen=True)
class Chain:
    """Hashes of the leading text up to each 1 KiB step and each part's end: two requests share
    n entries when they share the text up to `ends[n - 1]`; an entry at a part's end makes a
    saved prefix that ends there match only a request whose part ends there too."""

    entries: list[str]
    ends: list[int]  # chars of leading text each entry covers
    lead: int  # entries up to the end of the last lead message; 0 with no lead to save


def chain_of(lead: Lead) -> Chain:
    parts = lead.parts()
    text = "\x1e".join(parts)
    part_ends, at = [], 0
    for p in parts:
        at += len(p)
        part_ends.append(at)
        at += 1
    stops = sorted(set(range(PREFIX_CHUNK, len(text) + 1, PREFIX_CHUNK)) | set(part_ends[:-1]))
    entries, h, last = [], hashlib.sha256(), 0
    for stop in stops:
        h.update(text[last:stop].encode())
        entries.append(h.copy().hexdigest()[:12])
        last = stop
    lead_end = part_ends[-2]  # the last lead message's end, or the tools' with none
    n_lead = stops.index(lead_end) + 1 if lead.messages else 0
    return Chain(entries, stops, n_lead)


def _truncated(content: Any, n: int, tail: str) -> Any:
    """The first n characters of a content field's text, in its own shape, then `tail`."""
    if isinstance(content, str) or not isinstance(content, list):
        return _text(content)[:n] + tail
    kept: list[Any] = []
    for b in content:
        text = _text(b.get("text", "")) if isinstance(b, dict) else _text(b)
        if n <= 0:
            break
        kept.append({**b, "text": text[:n]} if isinstance(b, dict) else text[:n])
        n -= len(text)
    return [*kept, {"type": "text", "text": tail}]


def renders(lead: Lead, chars: int | None) -> list[Json] | None:
    """Two template requests that part where the shared leading text ends: at `chars` into it,
    or with nothing given, at the first user message. None when that falls in the tools, which
    cannot be cut."""
    params, tools = (len(json.dumps(x, sort_keys=True)) for x in (lead.params, lead.tools))
    if chars is not None and chars < params + 1 + tools:
        return None
    cut_at = chars if chars is not None else -1
    bodies = []
    for s in SENTINELS:
        messages, user = list(lead.messages), s
        at = params + tools + 2  # where the first message starts, after two separators
        for i, m in enumerate(lead.messages if cut_at >= 0 else []):
            size = len(_text(m.get("content")))
            if cut_at < at + size:
                cut = {**m, "content": _truncated(m.get("content"), max(0, cut_at - at), s)}
                messages, user = [*lead.messages[:i], cut], "."
                break
            at += size + 1
        turns = [*messages, {"role": "user", "content": user}]
        bodies.append({**lead.params, "tools": lead.tools, "messages": turns})
    return bodies


def boundaries(a: str, b: str) -> list[int]:
    """Where the text both renders share may end, latest first: after a newline that a tag
    follows."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    found, at = [], a.rfind(BOUNDARY, 0, n)
    while at >= 0 and len(found) < TRIES:
        found.append(at + 1)
        at = a.rfind(BOUNDARY, 0, at)
    return found


async def _tokens(upstream: Upstream, text: str) -> list[int] | None:
    reply = await upstream.post_json("/tokenize", {"content": text, "add_special": False})
    tokens = reply.get("tokens") if reply else None
    return tokens if isinstance(tokens, list) else None


async def exact_prefix(upstream: Upstream, lead: Lead, chars: int | None) -> str | None:
    """The rendered text a request starts with, up to `chars` of its leading text or to its first
    user turn, ending where the tokenizer splits the full prompt too; None when no such place
    is found."""
    bodies = renders(lead, chars)
    if bodies is None:
        return None
    texts = []
    for body in bodies:
        reply = await upstream.post_json("/apply-template", body)
        prompt = reply.get("prompt") if reply else None
        if not isinstance(prompt, str):
            return None
        texts.append(prompt)
    a, b = texts
    before, after = CONTEXT
    for end in boundaries(a, b):
        window = a[max(0, end - before) : end]
        cut = await _tokens(upstream, window)
        whole = await _tokens(upstream, a[max(0, end - before) : end + after])
        if (
            cut is not None
            and whole is not None
            and whole[: len(cut)] == cut
            and len(whole) > len(cut)
        ):
            return a[:end]
        log.info("prefix boundary at char %d splits a token; trying an earlier one", end)
    return None
