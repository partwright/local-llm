"""Pure parts: conversation key, Responses reshaping, token rules, slot queue and store, weights."""

import asyncio
import os
import time
from pathlib import Path

from local_llm.auth import is_remote, presented_token
from local_llm.conversation import conversation_key, normalize_responses_input
from local_llm.slots import SlotQueue, SlotStore
from local_llm.weights import list_weights


def test_conversation_key_ignores_later_turns() -> None:
    first = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
    later = {"messages": [*first["messages"], {"role": "assistant", "content": "a"}]}
    assert conversation_key(first) == conversation_key(later)


def test_conversation_key_counts_anthropic_system() -> None:
    msgs = [{"role": "user", "content": "u"}]
    assert conversation_key({"system": "a", "messages": msgs}) != conversation_key(
        {"system": "b", "messages": msgs}
    )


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


def test_weights_listed_with_sizes(tmp_path: Path) -> None:
    (tmp_path / "m" / "q4").mkdir(parents=True)
    (tmp_path / "m" / "q4" / "a.gguf").write_bytes(b"x" * 10)
    (tmp_path / "m" / "e.gguf_file").write_bytes(b"x" * 3)
    (tmp_path / "m" / "README.md").write_text("not weights")
    got = list_weights(tmp_path, {(tmp_path / "m" / "q4" / "a.gguf").resolve()})
    assert got == [
        {"path": "m/e.gguf_file", "bytes": 3, "loaded": False},
        {"path": "m/q4/a.gguf", "bytes": 10, "loaded": True},
    ]
