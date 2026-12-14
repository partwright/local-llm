"""Pure parts: conversation key, Responses reshaping, token rules, slot queue and store, config."""

import asyncio
import os
import time
from pathlib import Path

from local_llm.auth import is_remote, presented_token
from local_llm.config import Config
from local_llm.conversation import (
    conversation_key,
    cut_prefix,
    flatten_tool_references,
    key_trace,
    map_effort,
    normalize_responses_input,
    prefix_chain,
)
from local_llm.slots import SlotQueue, SlotStore


def test_conversation_key_ignores_later_turns() -> None:
    first = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
    later = {"messages": [*first["messages"], {"role": "assistant", "content": "a"}]}
    assert conversation_key(first) == conversation_key(later)


def test_conversation_key_counts_anthropic_system() -> None:
    msgs = [{"role": "user", "content": "u"}]
    assert conversation_key({"system": "a", "messages": msgs}) != conversation_key(
        {"system": "b", "messages": msgs}
    )


def test_conversation_key_is_the_one_slot_files_were_saved_under() -> None:
    body = {"system": "s", "messages": [{"role": "user", "content": "u"}]}
    assert conversation_key(body) == "7fca6382e45f72ffa4e9f9341ffc104f.bin"


def test_key_trace_marks_cache_control_per_block() -> None:
    marked = {"type": "text", "text": "u", "cache_control": {"type": "ephemeral"}}
    first = {
        "system": [{"type": "text", "text": "s"}],
        "messages": [{"role": "user", "content": [marked]}],
    }
    trace = key_trace(first)
    system, user = trace.split(" | ")
    assert len(system) == 6 and user.endswith("*")


def test_effort_renamed_in_each_api_field() -> None:
    table = {"medium": "high"}
    anthropic = {"output_config": {"effort": "medium"}}
    assert map_effort(anthropic, table) == ("medium", "high")
    assert anthropic == {"output_config": {"effort": "high"}}
    chat = {"reasoning_effort": "medium"}
    map_effort(chat, table)
    assert chat == {"reasoning_effort": "high"}
    responses = {"reasoning": {"effort": "medium"}}
    map_effort(responses, table)
    assert responses == {"reasoning": {"effort": "high"}}
    untouched = {"output_config": {"effort": "low"}}
    assert map_effort(untouched, table) is None and untouched["output_config"]["effort"] == "low"


def test_prefix_chain_shares_the_leading_chunks() -> None:
    tools = [{"name": "Read", "description": "d" * 3000, "cache_control": {"type": "ephemeral"}}]
    a = {
        "tools": tools,
        "system": "s" * 3000 + "session A" + "z" * 2000,
        "messages": [{"role": "user", "content": "x"}],
    }
    b = {
        "tools": [{k: v for k, v in tools[0].items() if k != "cache_control"}],
        "system": "s" * 3000 + "session B" + "z" * 2000,
        "messages": [{"role": "user", "content": "y"}],
    }
    ca, cb = prefix_chain(a), prefix_chain(b)
    shared = next(i for i, (x, y) in enumerate(zip(ca, cb, strict=False)) if x != y)
    assert shared == 5 and len(ca) == len(cb) == 7


def test_match_starts_from_a_contained_prefix_and_reports_a_parting(tmp_path: Path) -> None:
    store = SlotStore(tmp_path, cap_bytes=10**6)
    for name, chain, tokens in [
        ("short.bin", ["a", "b"], 50),
        ("snap.bin", ["a", "b"], 10),
        ("other.bin", ["a", "b", "c", "q"], 900),
        ("gone.bin", ["a", "b", "c", "d"], 1),
    ]:
        if name != "gone.bin":  # evicted state, prefix left behind
            (tmp_path / name).write_bytes(b"s")
        store.remember(name, chain, tokens)
    m = store.match(["a", "b", "c", "z"], min_chunks=2)
    assert (m.start, m.start_chunks, m.diverges_at) == ("snap.bin", 2, 3)
    assert store.match(["a", "y"], min_chunks=2).start is None


def test_cut_prefix_ends_inside_the_system_prompt() -> None:
    body = {
        "tools": [{"name": "t"}],
        "system": [{"type": "text", "text": "a" * 100}, {"type": "text", "text": "b" * 100}],
        "messages": [{"role": "user", "content": "q"}],
        "stream": True,
        "id_slot": 1,
    }
    tools_len = len('[{"name": "t"}]') + 1
    probe = cut_prefix(body, tools_len + 150)
    assert probe is not None
    assert [b["text"] for b in probe["system"]] == ["a" * 100, "b" * 50]
    assert probe["messages"] == [{"role": "user", "content": "."}] and probe["max_tokens"] == 1
    assert "stream" not in probe and "id_slot" not in probe
    assert cut_prefix(body, 3) is None  # inside the tools


def test_eviction_takes_the_prefix_along(tmp_path: Path) -> None:
    store = SlotStore(tmp_path, cap_bytes=1)
    (tmp_path / "old.bin").write_bytes(b"ss")
    store.remember("old.bin", ["a"], 2)
    store.evict()
    assert list(tmp_path.iterdir()) == []


def test_conversation_key_none_without_prompt() -> None:
    assert conversation_key({"prompt": "raw"}) is None


def test_responses_input_reshaped() -> None:
    body = {
        "input": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"type": "reasoning", "summary": []},
        ]
    }
    normalize_responses_input(body)
    assert body["input"] == [
        {"role": "user", "type": "message", "content": [{"type": "input_text", "text": "hi"}]},
        {
            "role": "assistant",
            "type": "message",
            "content": [{"type": "output_text", "text": "yo"}],
        },
    ]


def test_tool_reference_parts_become_text() -> None:
    reference = {"type": "tool_reference", "tool_name": "web_fetch"}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": [reference]}
    body = {
        "messages": [
            {"role": "user", "content": "weather"},
            {"role": "user", "content": [result, {"type": "text", "text": "Tool loaded."}]},
        ]
    }
    assert flatten_tool_references(body) == 1
    assert result["content"] == [{"type": "text", "text": "Tool web_fetch loaded."}]
    assert flatten_tool_references(body) == 0


def test_only_tailscale_callers_are_remote() -> None:
    assert not is_remote({"Authorization": "Bearer ollama"})
    assert is_remote({"X-Forwarded-For": "100.64.0.7"})
    assert is_remote({"Tailscale-User-Login": "someone@example.com"})


def test_both_token_dialects() -> None:
    assert presented_token({"Authorization": "Bearer abc"}) == "abc"
    assert presented_token({"x-api-key": "abc"}) == "abc"
    assert presented_token({}) == ""


def test_slot_affinity_and_forget() -> None:
    async def run() -> None:
        q = SlotQueue(2)
        slot, current = await q.acquire("a")
        assert not current
        await q.release(slot)
        assert await q.acquire("a") == (slot, True)
        await q.release(slot)
        q.forget()
        assert (await q.acquire("a"))[1] is False

    asyncio.run(run())


def test_slot_queue_waits_for_a_free_slot() -> None:
    async def run() -> None:
        q = SlotQueue(1)
        slot, _ = await q.acquire("a")
        waiter = asyncio.create_task(q.acquire("b"))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        await q.release(slot)
        assert (await asyncio.wait_for(waiter, 1))[0] == slot

    asyncio.run(run())


def test_store_evicts_oldest_past_cap(tmp_path: Path) -> None:
    for i, name in enumerate(["old.bin", "mid.bin", "new.bin"]):
        (tmp_path / name).write_bytes(b"x" * 10)
        os.utime(tmp_path / name, (time.time() + i, time.time() + i))
    SlotStore(tmp_path, cap_bytes=20).evict()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mid.bin", "new.bin"]


def test_state_config_overrides_defaults_key_by_key(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    (tmp_path / "config.toml").write_text("[server]\nslots = 3\n")
    cfg = Config.load(root / "config.toml", tmp_path, "llama-server")
    assert cfg.slots == 3 and cfg.ctx_per_slot == 131072 and cfg.port == 11434
    assert cfg.state == tmp_path
