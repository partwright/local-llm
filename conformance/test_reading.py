"""The readers: both listed, and once their models are downloaded, a picture and a text read alike
on the Mac and the phone. A blank picture and an invented sentence: no drawing library needed."""

from __future__ import annotations

import struct
import zlib

import httpx
import pytest

SENTENCE = "Меня зовут Марина Сергеевна Котова, я живу в Самаре."


def blank_png(width: int = 64, height: int = 32) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + b"\xff" * 3 * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def downloaded(client: httpx.Client, name: str) -> None:
    states = {s["name"]: s for s in client.get("/admin/readers").json()}
    if not states[name]["downloaded"]:
        pytest.skip(f"reader {name} not downloaded: POST /admin/readers/{name}/download")


@pytest.mark.coderote_gap
def test_both_readers_are_listed(client: httpx.Client) -> None:
    r = client.get("/admin/readers")
    assert r.status_code == 200
    assert {s["name"] for s in r.json()} == {"ocr", "ner"}


@pytest.mark.coderote_gap
def test_a_blank_picture_has_no_text(client: httpx.Client) -> None:
    downloaded(client, "ocr")
    r = client.post("/v1/ocr", files={"file": ("blank.png", blank_png())})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["text"] == "" and body["boxes"] == []
    assert (body["width"], body["height"]) == (64, 32)


@pytest.mark.coderote_gap
def test_invented_names_are_found_with_their_offsets(client: httpx.Client) -> None:
    downloaded(client, "ner")
    r = client.post("/v1/ner", json={"text": SENTENCE})
    assert r.status_code == 200, r.text
    found = [(e["label"], e["text"]) for e in r.json()["entities"]]
    assert ("FIRST_NAME", "Марина") in found and ("LAST_NAME", "Котова") in found
    for e in r.json()["entities"]:
        assert SENTENCE[e["start"] : e["end"]] == e["text"]
