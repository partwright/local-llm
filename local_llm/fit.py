"""Whether a model is likely to fit before it downloads: weight files, the KV cache its GGUF
header implies at the configured slots, context and cache type, and a margin, against the host's
memory budget (the `budget` seam). A warning, never a refusal: the estimate is coarse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .budget import GIB

# bytes per element of llama.cpp's KV cache types: block bytes / block elements
KV_TYPE_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}
CPU_FLAGS = ("--override-tensor", "-ot", "--cpu-moe", "-cmoe", "--n-cpu-moe", "-ncmoe")


# llama.cpp's period of sliding-window layers per architecture where the header gives none
# (load_swa_pattern in each src/models/<arch>.cpp): every n-th layer attends over everything.
SWA_PERIOD = {"gemma2": 2, "gemma3": 6, "gemma3n": 5, "gpt-oss": 2}
UBATCH = 512  # llama-server's default --ubatch-size, which a sliding-window cache holds beyond
CELL_PAD = 256  # llama.cpp pads a sliding-window cache to this many cells


def attention_layers(meta: dict[str, Any]) -> list[int]:
    """Layers with a KV cache of their own: all but recurrent ones, next-token heads (cached
    only in the MTP draft context) and Gemma's shared tail, which reads earlier layers' KV."""
    arch = meta["general.architecture"]
    blocks = int(meta[f"{arch}.block_count"])
    n = blocks - int(meta.get(f"{arch}.nextn_predict_layers", 0))
    n = min(n, blocks - int(meta.get(f"{arch}.attention.shared_kv_layers", 0)))
    recurrent = meta.get(f"{arch}.attention.recurrent_layers")
    if isinstance(recurrent, list):
        return [i for i in range(n) if not recurrent[i]]
    interval = meta.get(f"{arch}.full_attention_interval")
    if isinstance(interval, int) and interval > 0:
        return [i for i in range(n) if (i + 1) % interval == 0]
    return list(range(n))


def sliding(meta: dict[str, Any], layer: int) -> bool:
    """Whether a layer attends over a window, as llama.cpp's set_swa_pattern decides it."""
    arch = meta["general.architecture"]
    if not meta.get(f"{arch}.attention.sliding_window"):
        return False
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern", SWA_PERIOD.get(arch))
    if isinstance(pattern, list):
        return bool(pattern[layer])
    if isinstance(pattern, int):
        return pattern == 0 or layer % pattern < pattern - 1
    return False


@dataclass(frozen=True)
class KvShape:
    full: float  # bytes per token of context, layers attending over all of it
    window: float  # bytes per cached token, sliding-window layers
    window_tokens: int  # the window; 0 without sliding layers

    def bytes(self, slots: int, ctx_per_slot: int) -> float:
        """The cache llama-server allocates: a sliding layer keeps the window plus one ubatch per
        slot, padded, never more than the slot's context (llama-kv-cache-iswa.cpp)."""
        cells = min(ctx_per_slot, self.window_tokens + UBATCH)
        cells = -(-cells // CELL_PAD) * CELL_PAD
        return slots * (self.full * ctx_per_slot + self.window * cells)


def kv_shape(meta: dict[str, Any], kv_type: str) -> KvShape:
    arch = meta["general.architecture"]
    heads = meta[f"{arch}.attention.head_count"]
    # llama.cpp divides by layer 0's head count when the header gives no head size
    default = int(meta[f"{arch}.embedding_length"]) // int(
        heads[0] if isinstance(heads, list) else heads
    )
    key = int(meta.get(f"{arch}.attention.key_length", default))
    value = int(meta.get(f"{arch}.attention.value_length", default))
    key_swa = int(meta.get(f"{arch}.attention.key_length_swa", key))
    value_swa = int(meta.get(f"{arch}.attention.value_length_swa", value))
    kv_heads = meta.get(f"{arch}.attention.head_count_kv", heads)
    full = window = 0
    for i in attention_layers(meta):
        h = int(kv_heads[i] if isinstance(kv_heads, list) else kv_heads)
        if sliding(meta, i):
            window += h * (key_swa + value_swa)
        else:
            full += h * (key + value)
    size = KV_TYPE_BYTES[kv_type]
    swa = int(meta.get(f"{arch}.attention.sliding_window", 0)) if window else 0
    return KvShape(full * size, window * size, swa)


@dataclass(frozen=True)
class Fit:
    weights_gb: float  # every file the entry loads, projector and shard included
    kv_gb: float  # slots x (context x full layers + window x sliding layers)
    margin_gb: float
    total_gb: float
    budget_gb: float  # the host's, from the budget seam
    warning: str | None


def estimate(
    meta: dict[str, Any],
    weight_bytes: int,
    kv_type: str,
    slots: int,
    ctx_per_slot: int,
    margin_gb: float,
    budget: int,
    args: list[str],
) -> Fit:
    kv = kv_shape(meta, kv_type).bytes(slots, ctx_per_slot)
    total = weight_bytes + kv + margin_gb * GIB
    warning = None
    if total > budget:
        warning = (
            f"needs about {total / GIB:.1f} GiB (weights {weight_bytes / GIB:.1f}, KV "
            f"{kv / GIB:.1f} for {slots} x {ctx_per_slot} at {kv_type}, margin {margin_gb:g}) "
            f"against a {budget / GIB:.1f} GiB memory budget; fewer slots, a shorter context "
            "or a smaller KV type would help"
        )
        if any(a.split("=")[0] in CPU_FLAGS for a in args):
            warning += "; weights its flags keep on the CPU are counted against the budget here"
    return Fit(
        weights_gb=round(weight_bytes / GIB, 2),
        kv_gb=round(kv / GIB, 2),
        margin_gb=margin_gb,
        total_gb=round(total / GIB, 2),
        budget_gb=round(budget / GIB, 2),
        warning=warning,
    )
