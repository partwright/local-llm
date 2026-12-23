"""Reading: the OCR steps against a direct port of anketa's Kotlin, the NER tokenizer and spans, the
readers' load and release, and the routes, all on stand-in models and invented text."""

import asyncio
import hashlib
import io
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from local_llm.app import create_app
from local_llm.config import Config
from local_llm.plugins import Plugins
from local_llm.reading import ner, ocr
from local_llm.reading.readers import Readers, ReadingError, Settings
from tests.fakes import FakeBudget, FakeEngine, config

ROOT = Path(__file__).resolve().parent.parent
REMOTE = {"x-forwarded-for": "100.64.0.1"}
CHARS = ["П", "р", "и", "в", "е", "т", "'", "-"]
YML = """PostProcess:
  name: CTCLabelDecode
  character_dict:
  - П
  - р
  - и
  - в
  - е
  - т
  - ''''
  - '-'
"""


# OCR


def kotlin_tensor(image: np.ndarray, box: ocr.Box, w: int, h: int) -> np.ndarray:
    """Images.tensor of Steps.kt, pixel by pixel."""
    out = np.zeros((3, h, w), np.float32)
    sx, sy = box.width / w, box.height / h
    kx, ky = min(4, max(1, math.ceil(sx))), min(4, max(1, math.ceil(sy)))
    for y in range(h):
        for x in range(w):
            total = np.zeros(3)
            for j in range(ky):
                fy = min(max(y * sy + (j + 0.5) * sy / ky - 0.5, 0), box.height - 1)
                for i in range(kx):
                    fx = min(max(x * sx + (i + 0.5) * sx / kx - 0.5, 0), box.width - 1)
                    x0, y0 = int(fx), int(fy)
                    x1, y1 = min(x0 + 1, box.width - 1), min(y0 + 1, box.height - 1)
                    wx, wy = fx - x0, fy - y0
                    px = image[box.top : box.bottom, box.left : box.right].astype(float)
                    top = px[y0, x0] + (px[y0, x1] - px[y0, x0]) * wx
                    bottom = px[y1, x0] + (px[y1, x1] - px[y1, x0]) * wx
                    total += top + (bottom - top) * wy
            out[:, y, x] = total / (kx * ky * 255)
    return out


def test_the_resize_matches_kotlins_sampling_shrinking_and_growing() -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    for box, w, h in [(ocr.Box(3, 2, 50, 35), 9, 6), (ocr.Box(0, 0, 53, 37), 80, 48)]:
        got = ocr.tensor(image, box, w, h)[0]
        assert np.abs(got - kotlin_tensor(image, box, w, h)).max() < 1e-5


def test_regions_are_four_connected_in_raster_order_with_their_mean() -> None:
    score = np.zeros((6, 8), np.float32)
    score[1, 4:7] = 0.9
    score[2, 6] = 0.5  # joins the first by an edge
    score[3, 2] = 0.8  # touches nothing by an edge
    score[4, 3] = 0.8  # diagonal to the one above: a region of its own
    score[0, 0] = 0.3  # not above the threshold
    found = ocr.regions(score)
    assert [b for b, _ in found] == [
        ocr.Box(4, 1, 7, 3),
        ocr.Box(2, 3, 3, 4),
        ocr.Box(3, 4, 4, 5),
    ]
    assert found[0][1] == pytest.approx((0.9 * 3 + 0.5) / 4)


def test_regions_join_a_u_shape_through_a_later_row() -> None:
    score = np.zeros((4, 5), np.float32)
    score[0:3, 0] = score[0:3, 4] = score[2, 0:5] = 1.0
    [(box, mean)] = ocr.regions(score)
    assert box == ocr.Box(0, 0, 5, 3) and mean == pytest.approx(1.0)


def test_ctc_merges_repeats_and_drops_blanks() -> None:
    classes = len(CHARS) + 2
    columns = [1, 1, 0, 2, 3, 3, 0, 3, 9, 6]
    scores = np.eye(classes, dtype=np.float32)[columns]
    assert ocr.decode(scores, CHARS) == "Прии т"


def test_lines_group_by_half_the_boxs_height_in_whole_pixels() -> None:
    def at(left: int, top: int, height: int, text: str) -> ocr.Placed:
        return ocr.Placed(ocr.Box(left, top, left + 10, top + height), text)

    # 5 // 2 is 2: a box 2 px below the first is a new line, 1 px below joins it.
    text, placed = ocr.layout([at(50, 11, 5, "b"), at(0, 10, 5, " a "), at(0, 12, 5, "c")])
    assert text == "a b\nc"
    assert [p.text for p in placed] == [" a ", "b", "c"]


def test_the_alphabet_is_the_last_block_of_its_yml(tmp_path: Path) -> None:
    (tmp_path / "rec.yml").write_text(YML)
    assert ocr.alphabet(tmp_path / "rec.yml") == CHARS
    (tmp_path / "bad.yml").write_text(YML + "Other: 1\n")
    with pytest.raises(ValueError, match="not the last block"):
        ocr.alphabet(tmp_path / "bad.yml")


def picture(width: int = 200, height: int = 100) -> bytes:
    """An invented screenshot: a dark bar where a line of text would be."""
    image = Image.new("RGB", (width, height), (240, 240, 240))
    for x in range(40, 160):
        for y in range(40, 60):
            image.putpixel((x, y), (20, 20, 20))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class FakeDetector:
    """Marks the picture's dark pixels as text, at the detector's input size."""

    def __init__(self) -> None:
        self.inputs = ["x"]

    def run(self, feeds: dict[str, Any]) -> np.ndarray:
        x = feeds["x"]
        return (x[0].mean(axis=0) < -1).astype(np.float32)[None, None]


class FakeReader:
    """Spells «Привет» whatever the crop, and records the crop's shape."""

    def __init__(self) -> None:
        self.inputs = ["x"]
        self.shapes: list[tuple[int, ...]] = []

    def run(self, feeds: dict[str, Any]) -> np.ndarray:
        self.shapes.append(feeds["x"].shape)
        columns = [1, 0, 2, 3, 4, 5, 6]
        return np.eye(len(CHARS) + 2, dtype=np.float32)[columns][None]


def test_a_picture_reads_through_both_models() -> None:
    reader = FakeReader()
    read = ocr.read(
        picture(),
        lambda x: FakeDetector().run({"x": x}),
        lambda x: reader.run({"x": x}),
        CHARS,
    )
    assert read.text == "Привет"
    assert (read.width, read.height) == (200, 100)
    [placed] = read.placed
    # The core 120 x 20 at 192 x 96 grows by its unclip distance, back in picture pixels.
    assert placed.box.left < 40 and placed.box.right > 160 and placed.box.top < 40
    assert reader.shapes[-1][2] == 48


def test_a_file_that_is_no_picture_says_so() -> None:
    with pytest.raises(ocr.PictureError):
        ocr.pixels(b"not a picture")


# NER

VOCAB = {
    w: i
    for i, w in enumerate(
        [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "Мар",
            "##ина",
            "Ива",
            "##нова",
            "из",
            "Тулы",
            ",",
            ".",
        ]
    )
}
LABELS = ["O", "B-FIRST_NAME", "I-FIRST_NAME", "B-LAST_NAME", "B-CITY", "I-CITY"]


def test_words_split_at_spaces_and_each_mark_as_javas_classes_do() -> None:
    tokenizer = ner.WordPiece(VOCAB)
    text = "Марина,Иванова из Тулы."
    words = tokenizer.words(text)
    assert [text[a:b] for a, b in words] == ["Марина", ",", "Иванова из", "Тулы", "."]


def test_pieces_are_greedy_longest_and_an_unknown_word_is_one_piece() -> None:
    tokenizer = ner.WordPiece(VOCAB)
    text = "Марина Ивановна"
    pieces = tokenizer.pieces(text, tokenizer.words(text))
    assert [(p.id, p.start, p.end, p.word) for p in pieces] == [
        (VOCAB["Мар"], 0, 3, 0),
        (VOCAB["##ина"], 3, 6, 0),
        (VOCAB["[UNK]"], 7, 15, 1),
    ]


def test_spans_join_b_and_i_cut_trailing_marks_and_skip_earlier_finds() -> None:
    text = "Марина Иванова из Тулы. , [NAME-1]"
    tokenizer = ner.WordPiece(VOCAB)
    words = tokenizer.words(text)
    pieces = tokenizer.pieces(text, words)
    by_word = ["B-FIRST_NAME", "I-FIRST_NAME", "O", "B-CITY", "I-CITY", "B-CITY"]
    by_word += ["B-FIRST_NAME"] * (len(words) - len(by_word))
    found = [LABELS.index(by_word[p.word]) for p in pieces]
    skip = [(text.index("["), len(text))]
    got = ner.spans(text, words, pieces, found, LABELS, skip)
    # "," labelled B-CITY never starts one; the skipped placeholder is never labelled.
    assert [(e.label, e.text) for e in got] == [("FIRST_NAME", "Марина Иванова"), ("CITY", "Тулы")]
    assert (got[1].start, got[1].end) == (18, 22)


def test_a_long_text_is_read_in_windows_each_piece_from_its_most_central() -> None:
    tokenizer = ner.WordPiece(VOCAB)
    pieces = [ner.Piece(VOCAB["из"], i, i + 1, i) for i in range(10)]
    seen: list[list[int]] = []

    def encode(ids: np.ndarray) -> np.ndarray:
        seen.append(ids[0].tolist())
        call = len(seen)
        out = np.zeros((1, ids.shape[1], len(LABELS)), np.float32)
        out[0, :, call] = 1  # the first window says label 1, the second label 2
        return out

    labels = ner.label(encode, tokenizer, pieces, window=6, overlap=2)
    assert [ids[0] for ids in seen] == [VOCAB["[CLS]"]] * 2 and len(seen[0]) == 8
    # Windows 0-5, 4-9: pieces 4 and 5 sit 1 and 0 from the first's edge, 0 and 1 from the
    # second's, so 4 keeps the first window's label and 5 takes the second's.
    assert labels.tolist()[:6] == [1, 1, 1, 1, 1, 2] and labels.tolist()[6:] == [2] * 4


# Readers and routes


def pins(tmp: Path, models: dict[str, dict[str, bytes]]) -> tuple[Path, dict[str, bytes]]:
    lines, served = ['hosts = ["models.test"]'], {}
    for model, files in models.items():
        lines += [f'[models."{model}"]', "files = ["]
        for name, data in files.items():
            sha = hashlib.sha256(data).hexdigest()
            url = f"https://models.test/{model}/{name}"
            served[f"{model}/{name}"] = data
            lines.append(
                f'  {{ name = "{name}", bytes = {len(data)}, sha256 = "{sha}", url = "{url}" }},'
            )
        lines.append("]")
    path = tmp / "reading.toml"
    path.write_text("\n".join(lines) + "\n")
    return path, served


def transport(served: dict[str, bytes]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        key = request.url.path.lstrip("/")
        return httpx.Response(200, content=served[key]) if key in served else httpx.Response(404)

    return httpx.MockTransport(handle)


class FakeEncoder:
    """Labels «Марина» a first name and «Тулы» a city; records every window."""

    def __init__(self) -> None:
        self.inputs = ["input_ids", "attention_mask", "token_type_ids"]

    def run(self, feeds: dict[str, Any]) -> np.ndarray:
        ids = feeds["input_ids"][0]
        assert feeds["token_type_ids"].shape == feeds["input_ids"].shape
        out = np.zeros((1, len(ids), len(LABELS)), np.float32)
        for i, token in enumerate(ids.tolist()):
            label = {VOCAB["Мар"]: 1, VOCAB["##ина"]: 2, VOCAB["Тулы"]: 4}.get(token, 0)
            out[0, i, label] = 1
        return out


class Opened:
    def __init__(self) -> None:
        self.paths: list[str] = []

    def __call__(self, path: Path, threads: int) -> Any:
        self.paths.append(path.name)
        return {"det.onnx": FakeDetector, "rec.onnx": FakeReader}.get(path.name, FakeEncoder)()


def models() -> dict[str, dict[str, bytes]]:
    tokenizer = json.dumps({"model": {"vocab": VOCAB}}).encode()
    labels = json.dumps({"id2label": {str(i): n for i, n in enumerate(LABELS)}}).encode()
    return {
        "o": {"det.onnx": b"det", "rec.onnx": b"rec", "rec.yml": YML.encode()},
        "n": {"model.fp16.onnx": b"enc", "tokenizer.json": tokenizer, "config.json": labels},
    }


def app_with(tmp: Path, opened: Opened, idle: float = 30, ner_model: str = "n"):
    path, served = pins(tmp, models())
    reading = Settings(models=path, idle_unload_s=idle, ocr="o", ner=ner_model)
    cfg = replace(config(tmp), reading=reading)
    plugins = Plugins(engine=FakeEngine(), budget=FakeBudget(), reading=opened)
    return create_app(cfg, hub_transport=transport(served), plugins=plugins)


def downloaded(c: TestClient, name: str) -> None:
    assert c.post(f"/admin/readers/{name}/download").status_code == 202
    for _ in range(200):
        if next(s for s in c.get("/admin/readers").json() if s["name"] == name)["downloaded"]:
            return
        asyncio.run(asyncio.sleep(0.01))
    raise AssertionError(f"{name} never downloaded")


def test_a_picture_and_a_text_are_read_once_their_models_are_here(tmp_path: Path) -> None:
    opened = Opened()
    with TestClient(app_with(tmp_path, opened)) as c:
        r = c.post("/v1/ocr", files={"file": ("a.png", picture())})
        assert r.status_code == 409 and "not downloaded" in r.json()["detail"]
        downloaded(c, "ocr")
        downloaded(c, "ner")
        r = c.post("/v1/ocr", files={"file": ("a.png", picture())})
        body = r.json()
        assert body["text"] == "Привет" and body["width"] == 200
        assert body["boxes"][0]["text"] == "Привет"
        r = c.post("/v1/ner", json={"text": "Марина из Тулы", "skip": []})
        assert r.json()["entities"] == [
            {"start": 0, "end": 6, "label": "FIRST_NAME", "text": "Марина"},
            {"start": 10, "end": 14, "label": "CITY", "text": "Тулы"},
        ]
        r = c.post("/v1/ner", json={"text": "Марина из Тулы", "skip": [[10, 14]]})
        assert [e["text"] for e in r.json()["entities"]] == ["Марина"]
        # Loaded once each, held between requests.
        assert sorted(opened.paths) == ["det.onnx", "model.fp16.onnx", "rec.onnx"]
        assert all(s["loaded"] for s in c.get("/admin/readers").json())


def test_reading_errors_answer_with_their_cause(tmp_path: Path) -> None:
    with TestClient(app_with(tmp_path, Opened(), ner_model="")) as c:
        downloaded(c, "ocr")
        assert c.post("/v1/ocr", files={"file": ("a.png", b"nope")}).status_code == 400
        assert c.post("/v1/ner", json={"text": "x"}).status_code == 404
        assert c.post("/admin/readers/ner/download").status_code == 404
        r = c.post("/v1/ner", json={"text": "abc", "skip": [[2, 9]]})
        assert r.status_code == 422
        remote = c.post("/v1/ocr", files={"file": ("a.png", picture())}, headers=REMOTE)
        assert remote.status_code == 401


class NoOnnxruntime:
    def __call__(self, path: Path, threads: int) -> Any:
        raise ImportError("No module named 'onnxruntime'")


def test_a_site_without_the_reading_extra_answers_503_and_serves_the_rest(tmp_path: Path) -> None:
    with TestClient(app_with(tmp_path, NoOnnxruntime())) as c:  # pyright: ignore[reportArgumentType]
        downloaded(c, "ocr")
        r = c.post("/v1/ocr", files={"file": ("a.png", picture())})
        assert r.status_code == 503 and "reading extra" in r.json()["detail"]
        assert c.get("/v1/models").status_code == 200


def test_the_server_imports_without_numpy() -> None:
    """coderote's site has no reading extra: numpy, onnxruntime and Pillow load only with a reader."""
    blocked = "import sys; sys.modules.update(numpy=None, onnxruntime=None, PIL=None); "
    code = blocked + "import local_llm.app, local_llm.__main__"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parent.parent)


def test_a_reader_is_released_when_idle_and_its_files_removed(tmp_path: Path) -> None:
    opened = Opened()
    with TestClient(app_with(tmp_path, opened, idle=0.05)) as c:
        downloaded(c, "ocr")
        c.post("/v1/ocr", files={"file": ("a.png", picture())})
        for _ in range(100):
            if not c.get("/admin/readers").json()[0]["loaded"]:
                break
            asyncio.run(asyncio.sleep(0.01))
        assert c.get("/admin/readers").json()[0]["loaded"] is False
        c.post("/v1/ocr", files={"file": ("a.png", picture())})
        assert opened.paths.count("det.onnx") == 2
        freed = c.delete("/admin/readers/ocr").json()["freed_bytes"]
        assert freed == sum(len(d) for d in models()["o"].values())
        assert c.get("/admin/readers").json()[0]["downloaded"] is False


def test_the_settings_are_checked_at_start(tmp_path: Path) -> None:
    with pytest.raises(ReadingError, match="unknown"):
        Settings.from_table({"nope": 1}, tmp_path)
    with pytest.raises(ReadingError, match="window_tokens"):
        Settings.from_table({"window_tokens": 600}, tmp_path)
    with pytest.raises(ReadingError, match="overlap_tokens"):
        Settings.from_table({"window_tokens": 100, "overlap_tokens": 100}, tmp_path)
    path, _ = pins(tmp_path, models())
    with pytest.raises(ReadingError, match="no model 'x'"):
        Readers(Settings(models=path, ocr="x"), tmp_path)


@pytest.mark.parametrize("platform", ["mac", "android"])
def test_each_platform_pins_both_readers_models(tmp_path: Path, platform: str) -> None:
    cfg = Config.load(ROOT / "config.toml", tmp_path, "llama-server", platform)
    readers = Readers(cfg.reading, tmp_path)
    states = {n: readers.state(n) for n in readers.names()}
    assert states["ocr"]["model"] == "ppocr-v5-eslav" and states["ner"]["model"] == "rubert-pii-ner"
    assert all(s["total_bytes"] > 0 and not s["downloaded"] for s in states.values())
