"""Reading over HTTP: a picture's text, a text's named entities, and the readers' models. Same
token rule as every other route."""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from ..asr.models import ModelError, NotDownloaded
from .readers import Busy, Name, PictureError, Readers, ReaderState, ReadingError, UnknownReader

log = logging.getLogger(__name__)


class BoxOut(BaseModel):
    left: int
    top: int
    right: int = Field(description="Exclusive")
    bottom: int = Field(description="Exclusive")
    text: str


class Picture(BaseModel):
    text: str = Field(description="Lines top to bottom; boxes on one line joined by a space")
    boxes: list[BoxOut] = Field(description="Every box with text, in reading order")
    width: int
    height: int
    ms: int = Field(description="Time the models took, decoding included")


class Texts(BaseModel):
    text: str
    skip: list[tuple[int, int]] = Field(
        default_factory=list,
        description="[start, end) ranges read as context, never part of an entity: an earlier "
        "masker's finds",
    )


class EntityOut(BaseModel):
    start: int = Field(description="Code points into text")
    end: int = Field(description="Exclusive")
    label: str = Field(description="The model's type: FIRST_NAME, LAST_NAME, CITY, PASSPORT, ...")
    text: str


class Entities(BaseModel):
    entities: list[EntityOut]
    tokens: int = Field(description="Model tokens the text took")
    ms: int


class Freed(BaseModel):
    freed_bytes: int


def router(readers: Readers, guard: Any) -> APIRouter:
    """Routes over `readers`; `guard` is the token dependency."""
    api = APIRouter(tags=["reading"], dependencies=[guard])

    async def served(name: Name, work: Any) -> Any:
        try:
            return await work
        except UnknownReader as e:
            raise HTTPException(404, str(e)) from e
        except NotDownloaded as e:
            raise HTTPException(409, str(e)) from e
        except PictureError as e:
            raise HTTPException(400, str(e)) from e
        except ImportError as e:
            log.error("reader %s: the reading extra is not installed: %s", name, e)
            detail = f"{name}: the reading extra (onnxruntime, numpy, Pillow) is not installed: {e}"
            raise HTTPException(503, detail) from e
        except Exception as e:  # a model that fails to load or run: the client hears why
            log.exception("reader %s failed", name)
            raise HTTPException(503, f"{name} failed: {e}") from e

    @api.post("/v1/ocr")
    async def picture(file: Annotated[UploadFile, File()]) -> Picture:
        """A picture's printed text, PNG, JPEG or WebP as multipart `file`: PP-OCRv5's lines top to
        bottom, as anketa's ImageReader returns it, and each box with its text."""
        data = await file.read()
        started = time.perf_counter()
        read = await served(Name.OCR, readers.read(data))
        ms = round((time.perf_counter() - started) * 1000)
        log.info("ocr %dx%d: %d boxes in %d ms", read.width, read.height, len(read.placed), ms)
        boxes = [
            BoxOut(
                left=p.box.left, top=p.box.top, right=p.box.right, bottom=p.box.bottom, text=p.text
            )
            for p in read.placed
        ]
        return Picture(text=read.text, boxes=boxes, width=read.width, height=read.height, ms=ms)

    @api.post("/v1/ner")
    async def entities(body: Texts) -> Entities:
        """A text's named entities: names, places, streets, documents, phones; offsets in code
        points. Ranges in `skip` are read but never labelled."""
        for start, end in body.skip:
            if not 0 <= start <= end <= len(body.text):
                raise HTTPException(422, f"skip [{start}, {end}) outside the text")
        started = time.perf_counter()
        found = await served(Name.NER, readers.find(body.text, body.skip))
        ms = round((time.perf_counter() - started) * 1000)
        log.info("ner: %d tokens, %d entities in %d ms", found.tokens, len(found.entities), ms)
        out = [
            EntityOut(start=e.start, end=e.end, label=e.label, text=e.text) for e in found.entities
        ]
        return Entities(entities=out, tokens=found.tokens, ms=ms)

    @api.get("/admin/readers", tags=["admin"])
    async def states() -> list[ReaderState]:
        """Each reader's model, downloaded, loaded, its bytes and download progress."""
        return [readers.state(n) for n in readers.names()]

    @api.post(
        "/admin/readers/{name}/download", status_code=status.HTTP_202_ACCEPTED, tags=["admin"]
    )
    async def download(name: str) -> ReaderState:
        """Fetches the reader's pinned files in the background; a cut download resumes."""
        try:
            return readers.download(name)
        except UnknownReader as e:
            raise HTTPException(404, str(e)) from e
        except (ModelError, ReadingError) as e:
            raise HTTPException(422, str(e)) from e

    @api.delete("/admin/readers/{name}", tags=["admin"])
    async def remove(name: str) -> Freed:
        """Deletes the reader's files; 409 while it reads."""
        try:
            return Freed(freed_bytes=await readers.remove(name))
        except UnknownReader as e:
            raise HTTPException(404, str(e)) from e
        except Busy as e:
            raise HTTPException(409, str(e)) from e

    return api
