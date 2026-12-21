"""Whether a model is likely to fit the GPU before it downloads: weight files, the KV cache its
GGUF header implies at the configured slots, context and cache type, and a margin, against
Metal's recommended working set. A warning, never a refusal: the estimate is coarse."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)
GIB = 2**30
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


def _per_layer(value: Any, layers: list[int]) -> int:
    """A header value given once for all layers or as one per layer, summed over `layers`."""
    if isinstance(value, list):
        return sum(int(value[i]) for i in layers)
    return int(value) * len(layers)


def attention_layers(meta: dict[str, Any]) -> list[int]:
    """Layers that keep a KV cache: all of them but recurrent ones and next-token heads, which
    llama-server leaves out of the cache."""
    arch = meta["general.architecture"]
    n = int(meta[f"{arch}.block_count"]) - int(meta.get(f"{arch}.nextn_predict_layers", 0))
    recurrent = meta.get(f"{arch}.attention.recurrent_layers")
    if isinstance(recurrent, list):
        return [i for i in range(n) if not recurrent[i]]
    interval = meta.get(f"{arch}.full_attention_interval")
    if isinstance(interval, int) and interval > 0:
        return [i for i in range(n) if (i + 1) % interval == 0]
    return list(range(n))


def kv_bytes_per_token(meta: dict[str, Any], kv_type: str) -> float:
    """Keys and values one token takes across the attention layers."""
    arch = meta["general.architecture"]
    layers = attention_layers(meta)
    heads = meta[f"{arch}.attention.head_count"]
    default = int(meta[f"{arch}.embedding_length"]) // int(
        heads if isinstance(heads, int) else max(heads)
    )
    key = int(meta.get(f"{arch}.attention.key_length", default))
    value = int(meta.get(f"{arch}.attention.value_length", default))
    kv_heads = meta.get(f"{arch}.attention.head_count_kv", heads)
    return _per_layer(kv_heads, layers) * (key + value) * KV_TYPE_BYTES[kv_type]


def metal_working_set() -> int | None:
    """MTLDevice.recommendedMaxWorkingSetSize of the default GPU; None off macOS."""
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        device = metal.MTLCreateSystemDefaultDevice()
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        size = send(device, objc.sel_registerName(b"recommendedMaxWorkingSetSize"))
        return int(size) if device and size else None
    except (OSError, AttributeError) as e:
        log.warning("no Metal working set: %s", e)
        return None


@dataclass(frozen=True)
class Fit:
    weights_gb: float  # every file the entry loads, projector and shard included
    kv_gb: float  # slots x context x KV per token
    margin_gb: float
    total_gb: float
    working_set_gb: float | None  # None when neither Metal nor config gives one
    warning: str | None


def estimate(
    meta: dict[str, Any],
    weight_bytes: int,
    kv_type: str,
    slots: int,
    ctx_per_slot: int,
    margin_gb: float,
    working_set: int | None,
    args: list[str],
) -> Fit:
    kv = kv_bytes_per_token(meta, kv_type) * slots * ctx_per_slot
    total = weight_bytes + kv + margin_gb * GIB
    warning = None
    if working_set is not None and total > working_set:
        warning = (
            f"needs about {total / GIB:.1f} GiB (weights {weight_bytes / GIB:.1f}, KV "
            f"{kv / GIB:.1f} for {slots} x {ctx_per_slot} at {kv_type}, margin {margin_gb:g}) "
            f"against a {working_set / GIB:.1f} GiB Metal working set; fewer slots, a shorter "
            "context or a smaller KV type would help"
        )
        if any(a.split("=")[0] in CPU_FLAGS for a in args):
            warning += "; weights its flags keep on the CPU are counted as GPU memory here"
    return Fit(
        weights_gb=round(weight_bytes / GIB, 2),
        kv_gb=round(kv / GIB, 2),
        margin_gb=margin_gb,
        total_gb=round(total / GIB, 2),
        working_set_gb=round(working_set / GIB, 2) if working_set else None,
        warning=warning,
    )
