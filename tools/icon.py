# /// script
# requires-python = ">=3.13"
# dependencies = ["pillow"]
# ///
"""Draws assets/LocalLLM.icns: a chip with a speech ellipsis on the macOS icon tile.
Run with `uv run tools/icon.py`; install.sh only copies the result."""

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SS = 4  # supersampling; Pillow draws shapes without anti-aliasing
CANVAS = 1024
# Apple's macOS 11+ icon grid: an 824 px tile on a 1024 canvas, corner radius about 185
TILE = (100, 100, 924, 924)
TILE_RADIUS = 185
TOP, BOTTOM = (43, 47, 119), (14, 124, 134)
CHIP = (245, 247, 250)
# iconutil's iconset names and the pixel size each holds
ICONSET = {
    "icon_16x16.png": 16,
    "icon_16x16@2x.png": 32,
    "icon_32x32.png": 32,
    "icon_32x32@2x.png": 64,
    "icon_128x128.png": 128,
    "icon_128x128@2x.png": 256,
    "icon_256x256.png": 256,
    "icon_256x256@2x.png": 512,
    "icon_512x512.png": 512,
    "icon_512x512@2x.png": 1024,
}


def s(*v: float) -> tuple[int, ...]:
    return tuple(round(x * SS) for x in v)


def gradient(size: int) -> Image.Image:
    # top-left to bottom-right: the mean of a vertical and a horizontal ramp
    down = Image.linear_gradient("L").resize((size, size))
    ramp = ImageChops.add(down, down.rotate(90), scale=2.0)
    top, bottom = Image.new("RGB", (size, size), TOP), Image.new("RGB", (size, size), BOTTOM)
    return Image.composite(bottom, top, ramp)


def draw() -> Image.Image:
    size = CANVAS * SS
    tile = Image.new("L", (size, size))
    ImageDraw.Draw(tile).rounded_rectangle(s(*TILE), radius=TILE_RADIUS * SS, fill=255)

    shadow = Image.new("L", (size, size))
    ImageDraw.Draw(shadow).rounded_rectangle(
        s(TILE[0], TILE[1] + 12, TILE[2], TILE[3] + 12), radius=TILE_RADIUS * SS, fill=90
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(24 * SS))

    chip = Image.new("L", (size, size))
    d = ImageDraw.Draw(chip)
    lo, hi = 312, 712
    d.rounded_rectangle(s(lo, lo, hi, hi), radius=70 * SS, fill=255)
    for offset in (-110, 0, 110):
        c = 512 + offset
        for box in (
            # pins reach well inside the chip, so their rounded inner ends leave no notch
            (c - 22, lo - 72, c + 22, lo + 60),
            (c - 22, hi - 60, c + 22, hi + 72),
            (lo - 72, c - 22, lo + 60, c + 22),
            (hi - 60, c - 22, hi + 72, c + 22),
        ):
            d.rounded_rectangle(s(*box), radius=22 * SS, fill=255)
    for x in (412, 512, 612):  # the ellipsis is cut out, so the tile shows through
        d.ellipse(s(x - 36, 476, x + 36, 548), fill=0)

    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste((0, 0, 0, 255), mask=shadow)
    out.paste(gradient(size), mask=tile)
    out.paste(CHIP, mask=chip)
    return out.resize((CANVAS, CANVAS), Image.Resampling.LANCZOS)


def main() -> None:
    icon = draw()
    iconset = ROOT / ".cache" / "icon" / "LocalLLM.iconset"
    shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir(parents=True)
    for name, px in ICONSET.items():
        icon.resize((px, px), Image.Resampling.LANCZOS).save(iconset / name)
    (ROOT / "assets").mkdir(exist_ok=True)
    out = ROOT / "assets" / "LocalLLM.icns"
    subprocess.run(["iconutil", "-c", "icns", "-o", str(out), str(iconset)], check=True)
    print(out)


if __name__ == "__main__":
    main()
