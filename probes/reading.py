"""Do the readers' real models read an invented screenshot and find invented names?

uv run --extra reading python probes/reading.py [base_url] [font.ttf]  -> downloads both readers'
models through the server if missing, posts a drawn picture of Cyrillic text and an invented
sentence, prints what came back; PASS when the text and the entities are exact. The font must have
Cyrillic; macOS's Arial is the default. Runs from the Mac against a phone too (adb forward).
"""

import io
import sys
import time

import httpx
from PIL import Image, ImageDraw, ImageFont

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11434"
FONT = sys.argv[2] if len(sys.argv) > 2 else "/System/Library/Fonts/Supplemental/Arial.ttf"
# Invented, as anketa's rule asks: phones start +7 000.
LINES = [
    "Добрый день! Счёт на 34 500 рублей",
    "пришлю до 20.12.2026, мой номер",
    "+7 000 123-45-67",
]
SENTENCE = "Меня зовут Марина Сергеевна Котова, я живу в Самаре."
WANTED = [
    ("FIRST_NAME", "Марина"),
    ("MIDDLE_NAME", "Сергеевна"),
    ("LAST_NAME", "Котова"),
    ("CITY", "Самаре"),
]


def picture() -> bytes:
    font = ImageFont.truetype(FONT, 40)
    image = Image.new("RGB", (1080, 60 + 70 * len(LINES)), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(LINES):
        draw.text((40, 40 + 70 * i), line, fill=(20, 20, 20), font=font)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def ready(c: httpx.Client) -> None:
    for name in ("ocr", "ner"):
        c.post(f"/admin/readers/{name}/download").raise_for_status()
    while not all(s["downloaded"] for s in c.get("/admin/readers").json()):
        time.sleep(2)


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=600) as c:
        ready(c)
        ocr = c.post("/v1/ocr", files={"file": ("probe.png", picture())}).json()
        print(f"ocr {ocr['ms']} ms:\n{ocr['text']}")
        ner = c.post("/v1/ner", json={"text": SENTENCE}).json()
        found = [(e["label"], e["text"]) for e in ner["entities"]]
        print(f"ner {ner['ms']} ms: {found}")
    ok = ocr["text"] == "\n".join(LINES) and found == WANTED
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
