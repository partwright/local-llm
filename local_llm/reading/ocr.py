"""A picture's printed text through PP-OCRv5: the detector marks lines, the reader spells each one,
as anketa's ocr-paddle module does it step for step (Steps.kt), so the phone reads the same text
through this server as it did in-process. numpy for the arithmetic; the models come as callables."""

from __future__ import annotations

import io
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# A model: a float tensor and its shape in, a float tensor out.
Run = Callable[[NDArray[np.float32]], NDArray[np.float32]]
Floats = NDArray[np.float32]

# inference.yml of PP-OCRv5_mobile_det: resize_long, thresh, box_thresh, unclip_ratio.
LONG_SIDE = 960
THRESHOLD = np.float32(0.3)
BOX_THRESHOLD = 0.6
UNCLIP = np.float32(1.5)
STRIDE = 32
MIN_SIDE = 3
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# The reader's input height; past MAX_WIDTH a crop is no line and only feeds the model noise.
HEIGHT = 48
MAX_WIDTH = 3200
MAX_SAMPLES = 4  # samples per axis a shrinking resize averages, so thin strokes are not skipped
DICT_KEY = "character_dict:"


class PictureError(ValueError):
    """Not a picture Pillow can decode."""


@dataclass(frozen=True)
class Box:
    """Picture pixels, right and bottom exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class Placed:
    box: Box
    text: str


@dataclass(frozen=True)
class Read:
    text: str  # lines top to bottom, boxes on a line joined by a space
    placed: tuple[Placed, ...]  # in reading order, blank ones left out
    width: int
    height: int


def alphabet(yml: Path) -> list[str]:
    """The reader's characters from its inference.yml: the `character_dict` list, the file's last
    block, each item plain or single-quoted (PaddleX writes no other form)."""
    lines = yml.read_text(encoding="utf-8").split("\n")
    at = next((i for i, line in enumerate(lines) if line.strip() == DICT_KEY), None)
    if at is None:
        raise ValueError(f"{yml.name}: no {DICT_KEY}")
    chars = []
    for line in lines[at + 1 :]:
        if not line.startswith("  - "):
            if line.strip():
                raise ValueError(f"{yml.name}: {DICT_KEY} is not the last block")
            continue
        item = line[4:]
        if item.startswith("'") and item.endswith("'") and len(item) >= 2:
            item = item[1:-1].replace("''", "'")
        chars.append(item)
    return chars


def pixels(data: bytes) -> NDArray[np.uint8]:
    """Height x width x B, G, R, as Android's decoder hands anketa a bitmap: alpha and EXIF
    orientation ignored."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise PictureError(f"not a picture: {e}") from e
    return np.ascontiguousarray(rgb[:, :, ::-1])


def weights(size: int, out: int) -> Floats:
    """The out x size matrix of a bilinear resize that averages ceil(size/out) samples (at most
    MAX_SAMPLES) per output pixel: Images.tensor's sampling, one axis, in float32 like Kotlin."""
    s = np.float32(size) / np.float32(out)
    k = min(MAX_SAMPLES, max(1, math.ceil(float(s))))
    m = np.zeros((out, size), np.float32)
    rows = np.arange(out, dtype=np.float32)[:, None]
    taps = (np.arange(k, dtype=np.float32) + np.float32(0.5))[None, :]
    f = np.clip(rows * s + taps * s / np.float32(k) - np.float32(0.5), 0, size - 1).astype(
        np.float32
    )
    lo = f.astype(np.int64)
    hi = np.minimum(lo + 1, size - 1)
    w = (f - lo.astype(np.float32)) / np.float32(k)
    index = np.repeat(np.arange(out), k)
    np.add.at(m, (index, lo.ravel()), (np.float32(1) / np.float32(k) - w).ravel())
    np.add.at(m, (index, hi.ravel()), w.ravel())
    return m


def tensor(image: NDArray[np.uint8], box: Box, w: int, h: int) -> Floats:
    """`box` of `image` resized to w x h as B, G, R planes of 0..1: 1 x 3 x h x w."""
    crop = image[box.top : box.bottom, box.left : box.right].astype(np.float32)
    rows, cols = weights(box.height, h), weights(box.width, w)
    planes = [rows @ crop[:, :, c] @ cols.T for c in range(3)]
    return (np.stack(planes) / np.float32(255))[None].astype(np.float32)


def kotlin_round(x: float) -> int:
    """Math.round: half up, where Python's round goes to even."""
    return math.floor(x + 0.5)


def regions(score: Floats) -> list[tuple[Box, float]]:
    """Four-connected regions above THRESHOLD, each with its bounding box and mean score, in the
    raster order of their first pixel. Runs per row, joined across rows by union-find."""
    h, w = score.shape
    mask = score > THRESHOLD
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = mask
    edges = np.diff(padded, axis=1)
    rows_s, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    n = len(starts)
    if not n:
        return []
    sums = np.zeros((h, w + 1), np.float64)
    sums[:, 1:] = np.cumsum(score, axis=1, dtype=np.float64)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows_s, np.arange(h + 1))
    for y in range(h - 1):
        a, a_end = int(first[y]), int(first[y + 1])
        b, b_end = a_end, int(first[y + 2])
        while a < a_end and b < b_end:
            if max(starts[a], starts[b]) < min(ends[a], ends[b]):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            if ends[a] < ends[b]:
                a += 1
            else:
                b += 1
    found: dict[int, list[float]] = {}
    for i in range(n):
        y, x0, x1 = int(rows_s[i]), int(starts[i]), int(ends[i])
        total = float(sums[y, x1] - sums[y, x0])
        r = find(i)
        if r not in found:
            found[r] = [x0, y, x1, y + 1, total, x1 - x0]
            continue
        g = found[r]
        g[0], g[1], g[2], g[3] = min(g[0], x0), min(g[1], y), max(g[2], x1), max(g[3], y + 1)
        g[4] += total
        g[5] += x1 - x0
    # A root is its region's lowest run index, so its first pixel in raster order.
    return [
        (Box(int(g[0]), int(g[1]), int(g[2]), int(g[3])), g[4] / g[5])
        for _, g in sorted(found.items())
    ]


def boxes(image: NDArray[np.uint8], detector: Run) -> list[Box]:
    """DBPostProcess with its shipped settings, upright: a screenshot's lines are level."""
    height, width = image.shape[:2]
    scale = min(np.float32(1), np.float32(LONG_SIDE) / np.float32(max(width, height)))
    w = max(STRIDE, kotlin_round(float(np.float32(width) * scale / np.float32(STRIDE))) * STRIDE)
    h = max(STRIDE, kotlin_round(float(np.float32(height) * scale / np.float32(STRIDE))) * STRIDE)
    x = tensor(image, Box(0, 0, width, height), w, h)
    mean = np.array(MEAN, np.float32)[None, :, None, None]
    std = np.array(STD, np.float32)[None, :, None, None]
    out = detector(((x - mean) / std).astype(np.float32))
    if out.size != w * h:
        raise ValueError(f"the detector answered {list(out.shape)} for {w} x {h}")
    sx, sy = np.float32(width) / np.float32(w), np.float32(height) / np.float32(h)
    found = []
    for box, score in regions(out.reshape(h, w)):
        if score < BOX_THRESHOLD or min(box.width, box.height) < MIN_SIDE:
            continue
        # Unclip: the map marks a line's core, the reader needs its whole height.
        bw, bh = np.float32(box.width), np.float32(box.height)
        d = bw * bh * UNCLIP / (np.float32(2) * (bw + bh))
        placed = Box(
            max(0, int((box.left - d) * sx)),
            max(0, int((box.top - d) * sy)),
            min(width, int((box.right + d) * sx)),
            min(height, int((box.bottom + d) * sy)),
        )
        if placed.width > 0 and placed.height > 0:
            found.append(placed)
    return found


def decode(scores: Floats, chars: list[str]) -> str:
    """CTC: the best class per column, repeats merged, blanks (0) dropped; the last is a space."""
    out, last = [], 0
    for best in scores.argmax(axis=-1).tolist():
        if best != last and best != 0:
            out.append(" " if best == len(chars) + 1 else chars[best - 1])
        last = best
    return "".join(out)


def spell(image: NDArray[np.uint8], box: Box, reader: Run, chars: list[str]) -> str:
    width = min(MAX_WIDTH, max(1, kotlin_round(float(np.float32(HEIGHT) * box.width / box.height))))
    x = tensor(image, box, width, HEIGHT)
    out = reader(((x - np.float32(0.5)) / np.float32(0.5)).astype(np.float32))
    if out.shape[-1] != len(chars) + 2:
        raise ValueError(f"the reader has {out.shape[-1]} classes, the alphabet {len(chars) + 2}")
    return decode(out.reshape(-1, out.shape[-1]), chars)


def layout(placed: list[Placed]) -> tuple[str, list[Placed]]:
    """Lines top to bottom: a box joins the last line when its top is within half its own height
    (integer, as Kotlin divides) of that line's first box; boxes on a line left to right."""
    lines: list[list[Placed]] = []
    for item in sorted(placed, key=lambda p: (p.box.top, p.box.left)):
        if lines and abs(item.box.top - lines[-1][0].box.top) < item.box.height // 2:
            lines[-1].append(item)
        else:
            lines.append([item])
    ordered = [sorted(line, key=lambda p: p.box.left) for line in lines]
    text = "\n".join(" ".join(p.text.strip() for p in line) for line in ordered)
    return text, [p for line in ordered for p in line]


def read(data: bytes, detector: Run, reader: Run, chars: list[str]) -> Read:
    image = pixels(data)
    found = [Placed(b, spell(image, b, reader, chars)) for b in boxes(image, detector)]
    text, placed = layout([p for p in found if p.text.strip()])
    return Read(text, tuple(placed), image.shape[1], image.shape[0])
