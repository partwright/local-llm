"""The metadata at the head of a GGUF file: what a model's KV cache costs before it is loaded."""

from __future__ import annotations

import struct
from enum import IntEnum
from typing import IO, Any

MAGIC = b"GGUF"
ENDS = "the bytes end inside the header"
MAX_ARRAY_KEPT = 4096  # longer arrays (the vocabulary) are skipped, only their length kept


class ValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


SCALAR: dict[int, str] = {
    ValueType.UINT8: "<B",
    ValueType.INT8: "<b",
    ValueType.UINT16: "<H",
    ValueType.INT16: "<h",
    ValueType.UINT32: "<I",
    ValueType.INT32: "<i",
    ValueType.FLOAT32: "<f",
    ValueType.BOOL: "<?",
    ValueType.UINT64: "<Q",
    ValueType.INT64: "<q",
    ValueType.FLOAT64: "<d",
}


class GgufError(ValueError):
    pass


def _read(f: IO[bytes], fmt: str) -> Any:
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise GgufError(ENDS)
    return struct.unpack(fmt, data)[0]


def _string(f: IO[bytes]) -> str:
    n = _read(f, "<Q")
    data = f.read(n)
    if len(data) != n:
        raise GgufError(ENDS)
    return data.decode("utf-8", errors="replace")


def _value(f: IO[bytes], kind: int) -> Any:
    if kind == ValueType.STRING:
        return _string(f)
    if kind == ValueType.ARRAY:
        inner, n = _read(f, "<I"), _read(f, "<Q")
        if n > MAX_ARRAY_KEPT:
            if inner in SCALAR:
                size = struct.calcsize(SCALAR[inner]) * n
                if len(f.read(size)) != size:  # a seek would pass the end unnoticed
                    raise GgufError(ENDS)
            else:
                for _ in range(n):
                    _value(f, inner)
            return n
        return [_value(f, inner) for _ in range(n)]
    fmt = SCALAR.get(kind)
    if fmt is None:
        raise GgufError(f"unknown value type {kind}")
    return _read(f, fmt)


def metadata(f: IO[bytes], partial: bool = False) -> dict[str, Any]:
    """Every key of the header; an array longer than MAX_ARRAY_KEPT reads as its length. A
    stream that ends inside the header raises GgufError, or with `partial` returns the keys whole
    before the cut: the architecture's come before the vocabulary, which runs past 12 MB in
    Gemma 4's files."""
    if f.read(4) != MAGIC:
        raise GgufError("not a GGUF file")
    _read(f, "<I")  # version
    _read(f, "<Q")  # tensor count
    n = _read(f, "<Q")
    meta = {}
    for _ in range(n):
        try:
            key = _string(f)
            meta[key] = _value(f, _read(f, "<I"))
        except GgufError as e:
            if partial and truncated(e):
                break
            raise
    return meta


def architecture_read(meta: dict[str, Any]) -> bool:
    """Whether a partial read holds what the fit needs: the architecture and its layer count."""
    arch = meta.get("general.architecture")
    return isinstance(arch, str) and f"{arch}.block_count" in meta


def truncated(e: GgufError) -> bool:
    return str(e) == ENDS
