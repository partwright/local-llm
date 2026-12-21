"""The memory-fit estimate: KV per token from a GGUF header, against a working set."""

import io
import struct
from typing import Any

import pytest

from local_llm.fit import GIB, estimate, kv_bytes_per_token
from local_llm.gguf import GgufError, metadata, truncated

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
    assert kv_bytes_per_token(meta, "f16") == 20480
    assert kv_bytes_per_token(meta, "q8_0") == 20480 * 34 / 64


def test_estimate_warns_past_the_working_set_and_names_cpu_flags() -> None:
    meta = metadata(io.BytesIO(gguf(QWEN4)))
    fits = estimate(meta, 37 * GIB, "q8_0", 2, 131072, 3, 52 * GIB, [])
    assert fits.warning is None and fits.kv_gb == 2.66
    over = estimate(meta, 63 * GIB, "q8_0", 2, 131072, 3, 52 * GIB, ["--override-tensor", "x=CPU"])
    assert over.warning is not None and "68.7 GiB" in over.warning and "CPU" in over.warning
    assert estimate(meta, 63 * GIB, "q8_0", 2, 131072, 3, None, []).warning is None
