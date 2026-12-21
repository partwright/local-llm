"""The memory-fit estimate: KV per token from a GGUF header, against a working set."""

import io
import struct
from typing import Any

import pytest

from local_llm.fit import GIB, attention_layers, estimate, kv_shape
from local_llm.gguf import GgufError, architecture_read, metadata, truncated

ARCH = "qwen4exp"
# Qwen4-35B-A3B's header as unsloth's UD-Q4_K_XL file has it, read 2026-12-21; the vocabulary
# stands in as a long array the reader skips.
QWEN4 = {
    "general.architecture": ARCH,
    f"{ARCH}.block_count": 41,
    f"{ARCH}.nextn_predict_layers": 1,
    f"{ARCH}.embedding_length": 2048,
    f"{ARCH}.attention.head_count": 16,
    f"{ARCH}.attention.head_count_kv": 2,
    f"{ARCH}.attention.key_length": 256,
    f"{ARCH}.attention.value_length": 256,
    f"{ARCH}.attention.recurrent_layers": [i % 4 != 3 for i in range(39)] + [False, False],
    f"{ARCH}.full_attention_interval": 4,
    "tokenizer.ggml.token_type": list(range(5000)),
}


def gguf(meta: dict[str, Any]) -> bytes:
    """A GGUF header with these keys and no tensors."""

    def string(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()

    def value(v: Any) -> bytes:
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + string(v)
        inner = value(v[0])[:4]
        body = b"".join(value(x)[4:] for x in v)
        return struct.pack("<I", 9) + inner + struct.pack("<Q", len(v)) + body

    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta))
    return out + b"".join(string(k) + value(v) for k, v in meta.items())


def test_header_reads_and_a_short_read_asks_for_more() -> None:
    raw = gguf(QWEN4)
    meta = metadata(io.BytesIO(raw))
    assert meta[f"{ARCH}.block_count"] == 41 and meta["tokenizer.ggml.token_type"] == 5000
    with pytest.raises(GgufError) as e:
        metadata(io.BytesIO(raw[: len(raw) // 2]))
    assert truncated(e.value)


def test_kv_per_token_counts_only_attention_layers() -> None:
    meta = metadata(io.BytesIO(gguf(QWEN4)))
    # 10 attention layers x 2 KV heads x (256 + 256) x 2 bytes: docs/design.md's 20 KiB in f16
    assert kv_shape(meta, "f16").full == 20480
    assert kv_shape(meta, "q8_0").full == 20480 * 34 / 64


def test_estimate_warns_past_the_budget_and_names_cpu_flags() -> None:
    meta = metadata(io.BytesIO(gguf(QWEN4)))
    fits = estimate(meta, 37 * GIB, "q8_0", 2, 131072, 3, 52 * GIB, [])
    assert fits.warning is None and fits.kv_gb == 2.66
    over = estimate(meta, 63 * GIB, "q8_0", 2, 131072, 3, 52 * GIB, ["--override-tensor", "x=CPU"])
    assert over.warning is not None and "68.7 GiB" in over.warning and "CPU" in over.warning
    assert over.budget_gb == 52


GEMMA = "gemma4"
# gemma-4-E2B-it-Q4_0.gguf's header as ggml-org's file has it, read 2026-12-21: 15 layers of 35
# keep KV (the last 20 share it), every fifth attends over everything, the rest a 512 window.
GEMMA4_E2B = {
    "general.architecture": GEMMA,
    f"{GEMMA}.block_count": 35,
    f"{GEMMA}.embedding_length": 1536,
    f"{GEMMA}.attention.head_count": 8,
    f"{GEMMA}.attention.head_count_kv": 1,
    f"{GEMMA}.attention.key_length": 512,
    f"{GEMMA}.attention.value_length": 512,
    f"{GEMMA}.attention.sliding_window": 512,
    f"{GEMMA}.attention.shared_kv_layers": 20,
    f"{GEMMA}.attention.sliding_window_pattern": [i % 5 != 4 for i in range(35)],
    f"{GEMMA}.attention.key_length_swa": 256,
    f"{GEMMA}.attention.value_length_swa": 256,
}


def test_gemma_counts_its_window_and_skips_shared_layers() -> None:
    shape = kv_shape(GEMMA4_E2B, "f16")
    assert shape.full == 3 * 1 * (512 + 512) * 2  # layers 4, 9, 14
    assert shape.window == 12 * 1 * (256 + 256) * 2
    assert shape.window_tokens == 512
    # a sliding layer holds the window plus a ubatch per slot, not the context
    assert shape.bytes(2, 131072) == 2 * (shape.full * 131072 + shape.window * 1024)
    # a context shorter than that caps it, padded to 256 cells
    assert shape.bytes(1, 600) == shape.full * 600 + shape.window * 768


def test_a_window_period_from_the_architecture_when_the_header_has_none() -> None:
    meta = {
        "general.architecture": "gemma3",
        "gemma3.block_count": 12,
        "gemma3.embedding_length": 256,
        "gemma3.attention.head_count": 4,
        "gemma3.attention.head_count_kv": 1,
        "gemma3.attention.sliding_window": 1024,
    }
    shape = kv_shape(meta, "f16")
    assert shape.full == 2 * (64 + 64) * 2  # layers 5 and 11 of 12
    assert shape.window == 10 * (64 + 64) * 2
    meta["gemma3.attention.sliding_window"] = 0  # no window: every layer full
    assert kv_shape(meta, "f16").full == 12 * (64 + 64) * 2


def test_a_hybrid_without_a_layer_list_attends_one_layer_in_four() -> None:
    # Qwen3.5-4B's header less its recurrent_layers: coderote's case, 32 KiB a token
    meta = {
        "general.architecture": "qwen35",
        "qwen35.block_count": 32,
        "qwen35.embedding_length": 2560,
        "qwen35.attention.head_count": 16,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256,
        "qwen35.full_attention_interval": 4,
    }
    assert kv_shape(meta, "f16").full == 32768


def test_per_layer_heads_sum_and_the_head_size_divides_by_layer_zero() -> None:
    meta = {
        "general.architecture": "x",
        "x.block_count": 3,
        "x.embedding_length": 256,
        "x.attention.head_count": [4, 8, 8],
        "x.attention.head_count_kv": [2, 0, 2],
    }
    assert kv_shape(meta, "f16").full == 2 * 2 * (64 + 64) * 2  # 256 / 4, not 256 / 8


def test_the_next_token_head_keeps_no_cache_in_the_main_context() -> None:
    # coderote counted Qwen4's MTP layer (11 of 41); llama.cpp caches it only in the draft context
    assert len(attention_layers(QWEN4)) == 10


def test_a_partial_read_keeps_the_keys_before_the_cut() -> None:
    raw = gguf(QWEN4)
    meta = metadata(io.BytesIO(raw[: len(raw) - 100]), partial=True)
    assert architecture_read(meta) and "tokenizer.ggml.token_type" not in meta
    assert not architecture_read(metadata(io.BytesIO(raw[:40]), partial=True))
