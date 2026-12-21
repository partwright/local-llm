"""Audio into the recognisers' one format, f32 mono at 16 kHz: WebSocket frames as sent, WAV files
of 16-bit PCM or f32 at any rate and channel count. Resampling is linear and in plain Python: no
numpy or soxr wheel is known for Android's CPython, and a recogniser hears speech band-limited
far below either rate, so a better filter buys nothing a transcript shows."""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass

from .protocols import RATE, Samples

PCM, FLOAT, EXTENSIBLE = 1, 3, 0xFFFE  # WAVE format tags
FMT = struct.Struct("<HHIIHH")  # tag, channels, rate, byte rate, block align, bits


class AudioError(ValueError):
    pass


def frame(data: bytes) -> Samples:
    """A WebSocket frame of f32 little-endian samples."""
    if len(data) % 4:
        raise AudioError(f"a frame of {len(data)} bytes is not whole f32 samples")
    out = Samples("f", data)
    if sys.byteorder != "little":
        out.byteswap()
    return out


@dataclass(frozen=True)
class Wav:
    rate: int
    channels: int
    samples: Samples  # interleaved


def read_wav(data: bytes) -> Wav:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError("not a WAV file (RIFF/WAVE)")
    at, fmt, body = 12, None, None
    while at + 8 <= len(data):
        kind, size = data[at : at + 4], struct.unpack_from("<I", data, at + 4)[0]
        chunk = data[at + 8 : at + 8 + size]
        if kind == b"fmt ":
            fmt = chunk
        elif kind == b"data":
            body = chunk
        at += 8 + size + (size & 1)  # chunks are word-aligned
    if fmt is None or body is None or len(fmt) < FMT.size:
        raise AudioError("WAV without fmt or data chunk")
    tag, channels, rate, _, _, bits = FMT.unpack_from(fmt)
    if tag == EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]  # the subformat GUID's first two bytes
    if channels < 1 or rate < 1:
        raise AudioError(f"WAV of {channels} channels at {rate} Hz")
    if tag == PCM and bits == 16:
        pcm = Samples("h", body[: len(body) // 2 * 2])
        if sys.byteorder != "little":
            pcm.byteswap()
        samples = Samples("f", (s / 32768 for s in pcm))
    elif tag == FLOAT and bits == 32:
        samples = frame(body[: len(body) // 4 * 4])
    else:
        raise AudioError(f"WAV format {tag} at {bits} bits; 16-bit PCM or 32-bit float only")
    return Wav(rate, channels, samples)


def mono(samples: Samples, channels: int) -> Samples:
    if channels == 1:
        return samples
    n = len(samples) // channels
    return Samples(
        "f", (sum(samples[i * channels : (i + 1) * channels]) / channels for i in range(n))
    )


def resample(samples: Samples, rate: int, to: int = RATE) -> Samples:
    if rate == to or not samples:
        return samples
    n = len(samples) * to // rate
    last = len(samples) - 1
    out = Samples("f", bytes(4 * n))
    step = rate / to
    for i in range(n):
        x = i * step
        j = int(x)
        k = min(j + 1, last)
        out[i] = samples[j] + (samples[k] - samples[j]) * (x - j)
    return out


def to_speech(data: bytes) -> Samples:
    """A WAV file as the recognisers take it."""
    wav = read_wav(data)
    return resample(mono(wav.samples, wav.channels), wav.rate)
