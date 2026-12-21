"""The exact prefix: leads converted as llama-server converts each API, renders that part where
conversations do, and a boundary the tokenizer keeps."""

import asyncio
import json

from local_llm.prefix import Json, Lead, exact_prefix, lead_of, renders
from tests.fakes import render

TOOL = {"type": "function", "function": {"name": "Read", "description": "d", "parameters": {}}}


def test_anthropic_lead_joins_system_blocks_and_masks_the_billing_stamp() -> None:
    body = {
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2; cch=a5145;"},
            {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}},
        ],
        "tools": [{"name": "Read", "description": "d", "input_schema": {}, "cache_control": {}}],
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}],
    }
    lead = lead_of("/v1/messages", body)
    assert lead == Lead(
        {"reasoning_effort": "high"},
        [TOOL],
        [
            {
                "role": "system",
                "content": "x-anthropic-billing-header: cc_version=2; cch=fffff;rules",
            }
        ],
        "q",
    )


def test_responses_lead_takes_instructions_and_developer_items() -> None:
    body = {
        "instructions": "be brief",
        "tools": [
            {"type": "function", "name": "Read", "description": "d", "parameters": {}},
            {"type": "web_search"},
        ],
        "reasoning": {"effort": "low"},
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "env"}]},
            {"role": "user", "content": "q"},
        ],
    }
    lead = lead_of("/v1/responses", body)
    assert lead is not None and lead.tools == [TOOL] and lead.user == "q"
    assert lead.messages == [
        {"role": "system", "content": "be brief"},
        {"role": "developer", "content": [{"type": "text", "text": "env"}]},
    ]
    assert lead.params == {"reasoning_effort": "low"}
    assert lead_of("/completion", {"prompt": "raw"}) is None


def test_renders_part_inside_a_message_and_never_inside_the_tools() -> None:
    lead = Lead({}, [], [{"role": "system", "content": "abcdef"}], "q")
    head = len("{}") + len("[]") + 2
    a, b = renders(lead, head + 3) or []
    assert a["messages"] == [
        {"role": "system", "content": "abcA"},
        {"role": "user", "content": "."},
    ]
    assert b["messages"][0]["content"] == "abcB"
    whole = renders(lead, None) or []
    assert whole[0]["messages"][-1] == {"role": "user", "content": "A"}
    assert renders(lead, 2) is None


class Stub:
    """Renders as Qwen4 does; its tokenizer joins a newline to a following `<sec`."""

    async def post_json(self, path: str, body: Json) -> Json | None:
        if path == "/apply-template":
            return {"prompt": render(body)}
        text, tokens, i = body["content"], [], 0
        while i < len(text):
            n = 5 if text.startswith("\n<sec", i) else 1
            tokens.append(hash(text[i : i + n]))
            i += n
        return {"tokens": tokens}


def test_exact_prefix_skips_a_boundary_the_tokenizer_would_split() -> None:
    system = "intro\n<doc>\nshared\n<sec>\ntail A"
    lead = Lead({}, [TOOL], [{"role": "system", "content": system}], "q")
    at = len("{}") + len(json.dumps([TOOL], sort_keys=True)) + 2  # where the system text starts
    text = asyncio.run(exact_prefix(Stub(), lead, at + system.index("tail") + 5))
    assert text is not None and text.endswith("<|im_start|>system\nintro\n")
    whole = asyncio.run(exact_prefix(Stub(), lead, None))
    assert whole is not None and whole.endswith(system + "<|im_end|>\n")
