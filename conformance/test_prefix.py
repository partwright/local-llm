"""The saved prefix: prompt tokens reused, read from the server's own counts, not wall time."""

from __future__ import annotations

import httpx
import pytest

from .chat import Json, chat, filler, prompt_tokens, reused

# 10.6k characters, past config.toml's [prefix] min_chars of 8192; 5k tokens on Qwen2.5's vocabulary
SYSTEM_WORDS = 1000
SHARE = 0.8  # of the shared prompt a later turn must take from the cache


def conversation(seed: int, question: str) -> list[Json]:
    return [
        {"role": "system", "content": filler(seed, SYSTEM_WORDS)},
        {"role": "user", "content": question},
    ]


def test_new_conversation_reuses_a_shared_system_prompt(client: httpx.Client, model: str) -> None:
    """A, then C with another system prompt (evicts the slot), then B sharing A's: B reads
    A's system prompt from the saved prefix."""
    a = chat(client, model, conversation(101, "Say OK."), max_tokens=4)
    chat(client, model, conversation(202, "Say OK."), max_tokens=4)
    b = chat(client, model, conversation(101, "Say DONE."), max_tokens=4)
    shared = prompt_tokens(a) - 16  # A's prompt less its own short question and the template
    assert reused(b) >= SHARE * shared, (reused(b), shared)


@pytest.mark.coderote_gap
def test_conversation_resumes_after_another(client: httpx.Client, model: str) -> None:
    """A1, then C (evicts the slot), then A2 continuing A1: A2 reuses all of A1, not only its
    system prompt."""
    first = conversation(303, filler(304, SYSTEM_WORDS // 2) + "\nSay OK.")
    a1 = chat(client, model, first, max_tokens=4)
    chat(client, model, conversation(404, "Say OK."), max_tokens=4)
    second = [
        *first,
        {"role": "assistant", "content": a1["choices"][0]["message"]["content"]},
        {"role": "user", "content": "Now say DONE."},
    ]
    a2 = chat(client, model, second, max_tokens=4)
    assert reused(a2) >= 0.9 * prompt_tokens(a1), (reused(a2), prompt_tokens(a1))
