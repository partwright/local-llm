"""Speech over HTTP: a WebSocket stream of frames, OpenAI's transcription of a whole file, the
recognisers' models and the replacement list. Same token rule as every other route."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, SecretStr, StrictBool

from . import listed
from .audio import AudioError, frame, to_speech
from .merge import MergeError, Together, collapsed
from .models import ModelError, NotDownloaded
from .protocols import RATE, Fixed, Paced, Samples, Utterance
from .speech import Busy, RecogniserState, Speech, SpeechError, UnknownRecogniser

log = logging.getLogger(__name__)
FINISH = "finish"  # the text frame that ends a stream
FILE_FRAME = RATE  # samples a whole file is fed in, under any helper's frame limit
JSON, TEXT = "json", "text"
BOTH = "+"  # a transcription's model "gigaam+tinyasr": the recognisers merged
_GONE: dict[str, Any] = {}  # the client left while frames were caught up


class Freed(BaseModel):
    freed_bytes: int


class SpanOut(BaseModel):
    start: int
    end: int
    heard: str
    sound: bool = Field(description="Matched by sound, not a listed form")


class Transcription(BaseModel):
    text: str
    spans: list[SpanOut] = Field(description="Stretches the postprocess replaced")


class Replacement(BaseModel):
    canonical: str = Field(description="The spelling written")
    heard: list[str] = Field(description="How a recogniser hears it")


def out(fixed: Fixed, done: bool, engines: dict[str, Any] | None = None) -> dict[str, Any]:
    spans = [
        {"start": s.start, "end": s.end, "heard": s.heard, "sound": s.sound} for s in fixed.spans
    ]
    message: dict[str, Any] = {"text": fixed.text, "done": done, "spans": spans}
    if engines is not None:
        message["engines"] = engines
    return message


def heard(frame: str | None) -> tuple[str, str] | None:
    """A text frame naming an engine and its text, or None."""
    try:
        message = json.loads(frame or "")
    except ValueError:
        return None
    if not isinstance(message, dict):
        return None
    engine, text = message.get("engine"), message.get("text")
    if isinstance(engine, str) and engine and isinstance(text, str):
        return engine, text
    return None


def feed(utterance: Utterance, samples: Samples) -> str:
    for at in range(0, len(samples), FILE_FRAME):
        utterance.accept(samples[at : at + FILE_FRAME])
    return utterance.finish()


class Keep(BaseModel):
    keep: bool


class Download(BaseModel):
    github_token: SecretStr = Field(
        SecretStr(""), description="Reads the adapter's private repository, this once; never kept"
    )


class Languages(BaseModel):
    languages: list[str] = Field(description="Codes, the start one first; one fixes the language")


class WordFields(BaseModel):
    timestamps: StrictBool | None = Field(
        None, description="Each word's start and end; absent: as is"
    )
    probabilities: StrictBool | None = Field(
        None, description="Each word's log-probability; absent: as is"
    )


class Opened:
    """The utterance a request reads, over every recogniser it names, and each recogniser's own,
    handed back at the end."""

    def __init__(self, speech: Speech) -> None:
        self._speech = speech
        self.parts: list[tuple[str | None, Utterance]] = []
        self.utterance: Together | None = None

    async def open(
        self,
        names: list[str | None],
        words: tuple[str, ...] = (),
        skip: tuple[str, ...] = (),
        agree: int = 0,
        pause: float | None = None,
        draft: float | None = None,
    ) -> Together:
        """A failure hands back what opened."""
        try:
            for name in names:
                self.parts.append((name, await self._speech.open(name, words)))
            for _, utterance in self.parts:
                if isinstance(utterance, Paced):
                    utterance.pace(pause, draft)
            labels = [name or self._speech.settings.default for name, _ in self.parts]
            shown = [self._speech.held(name).shown for name, _ in self.parts]
            self.utterance = Together(labels, [u for _, u in self.parts], skip, agree, shown)
        except BaseException:
            await self.done()
            raise
        return self.utterance

    async def done(self) -> None:
        if self.utterance is not None:
            await asyncio.to_thread(self.utterance.close)
        for name, utterance in self.parts:
            await self._speech.done(name, utterance)
        self.parts = []


def router(speech: Speech, guard: Any) -> APIRouter:
    """Routes over `speech`; `guard` is the token dependency."""
    api = APIRouter(tags=["speech"], dependencies=[guard])

    @api.websocket("/v1/audio/stream")
    async def stream(
        ws: WebSocket,
        recogniser: Annotated[list[str] | None, Query()] = None,
        word: Annotated[list[str] | None, Query()] = None,
        skip: Annotated[list[str] | None, Query()] = None,
        agree: Annotated[int, Query(ge=0)] = 0,
        pause: Annotated[float | None, Query(gt=0)] = None,
        draft: Annotated[float | None, Query(gt=0)] = None,
    ) -> None:
        """Binary frames of f32 LE mono 16 kHz in; per frame, the whole text so far as JSON
        {text, done, spans}; the text frame `finish` ends with done; an error is a JSON
        {error} and a close. Several `recogniser`s each take every frame; a text frame
        {"engine", "text"} adds an engine whose text the client has, such as Yandex's. Until the
        end the text is the first recogniser's; `done` brings the merged text and `engines`, each
        engine's own text and a recogniser's words with the times and log-probabilities it is set
        to give. Each `skip`
        word is cut from the start of every engine's final text before the merge: a wake word.
        With `agree`, a dispute that many engines settle alike is their words alone. `pause` is the
        silence that closes a part, `draft` how many seconds of an open part pass between its
        drafts, for a recogniser that has them (GigaAM's); the others ignore both."""
        await ws.accept()
        opened = Opened(speech)
        names: list[str | None] = list(recogniser or [None])
        try:
            utterance = await opened.open(
                names, tuple(word or ()), tuple(skip or ()), agree, pause, draft
            )
        except (UnknownRecogniser, NotDownloaded, MergeError) as e:
            return await fail(ws, str(e), status.WS_1008_POLICY_VIOLATION)
        except Exception as e:  # a library's load failure: the client hears why
            log.exception("recogniser %s failed to start", names)
            return await fail(ws, f"recogniser failed to start: {e}", status.WS_1011_INTERNAL_ERROR)
        try:
            await run(ws, utterance)
        finally:
            await asyncio.shield(opened.done())

    async def run(ws: WebSocket, utterance: Together) -> None:
        # Frames that came while the last reply was worked out are read together, answered once:
        # a reply that takes longer than a frame never builds a queue behind it.
        inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        reader = asyncio.create_task(read(ws, inbox))
        try:
            await answer(ws, utterance, inbox)
        finally:
            reader.cancel()

    async def read(ws: WebSocket, inbox: asyncio.Queue[dict[str, Any] | None]) -> None:
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                inbox.put_nowait(dict(message))
        except (WebSocketDisconnect, RuntimeError):
            pass
        inbox.put_nowait(None)

    async def answer(
        ws: WebSocket, utterance: Together, inbox: asyncio.Queue[dict[str, Any] | None]
    ) -> None:
        later: dict[str, Any] | None = None  # read while catching up, answered next
        while True:
            message, later = (later, None) if later is not None else (await inbox.get(), None)
            if message is None or message is _GONE:
                return
            try:
                if message.get("bytes") is not None:
                    frames = [frame(message["bytes"])]
                    while not inbox.empty():
                        more = inbox.get_nowait()
                        if more is None or more.get("bytes") is None:
                            later = more if more is not None else _GONE
                            break
                        frames.append(frame(more["bytes"]))
                    if len(frames) > 1:
                        log.debug("speech stream caught up %d frames in one reply", len(frames))
                    fixed = await asyncio.to_thread(partial, utterance, frames)
                    await ws.send_json(out(fixed, False))
                elif message.get("text") == FINISH:
                    fixed = await asyncio.to_thread(final, utterance)
                    await ws.send_json(out(fixed, True, utterance.engines))
                    return await ws.close()
                elif (engine := heard(message.get("text"))) is not None:
                    utterance.add(*engine)
                else:
                    return await fail(
                        ws,
                        f"text frames: {FINISH!r} or {{engine, text}}",
                        status.WS_1003_UNSUPPORTED_DATA,
                    )
            except (AudioError, MergeError) as e:
                return await fail(ws, str(e), status.WS_1003_UNSUPPORTED_DATA)
            except WebSocketDisconnect:
                return
            except Exception as e:  # the recogniser broke mid-utterance: a helper died
                log.exception("recognition failed")
                return await fail(ws, f"recognition failed: {e}", status.WS_1011_INTERNAL_ERROR)

    def partial(utterance: Together, frames: list[Samples]) -> Fixed:
        text = ""
        for samples in frames:
            text = utterance.accept(samples)
        return speech.fix(text)

    def final(utterance: Together) -> Fixed:
        return collapsed(speech.fix(utterance.finish()))

    async def fail(ws: WebSocket, error: str, code: int) -> None:
        log.warning("speech stream closed: %s", error)
        try:
            await ws.send_json({"error": error})
            await ws.close(code)
        except (WebSocketDisconnect, RuntimeError):
            pass  # the client left first

    @api.post(
        "/v1/audio/transcriptions",
        summary="OpenAI-shaped transcription of a WAV file (16-bit PCM or f32, any rate)",
        response_model=None,
    )
    async def transcribe(
        file: Annotated[UploadFile, File()],
        model: Annotated[
            str | None, Form(description="A recogniser's name, or two joined by + to merge")
        ] = None,
        response_format: Annotated[str, Form()] = JSON,
    ) -> Transcription | PlainTextResponse:
        if response_format not in (JSON, TEXT):
            raise HTTPException(400, f"response_format {response_format!r}: json or text")
        try:
            samples = await asyncio.to_thread(to_speech, await file.read())
        except AudioError as e:
            raise HTTPException(400, str(e)) from e
        opened = Opened(speech)
        names: list[str | None] = list(model.split(BOTH)) if model else [None]
        try:
            utterance = await opened.open(names)
        except UnknownRecogniser as e:
            raise HTTPException(404, str(e)) from e
        except MergeError as e:
            raise HTTPException(422, str(e)) from e
        except NotDownloaded as e:
            raise HTTPException(409, str(e)) from e
        try:
            text = await asyncio.to_thread(feed, utterance, samples)
        except (RuntimeError, OSError) as e:
            log.exception("transcription failed")
            raise HTTPException(503, f"recognition failed: {e}") from e
        finally:
            await opened.done()
        fixed = collapsed(speech.fix(text))
        if response_format == TEXT:
            return PlainTextResponse(fixed.text)
        spans = [
            SpanOut(start=s.start, end=s.end, heard=s.heard, sound=s.sound) for s in fixed.spans
        ]
        return Transcription(text=fixed.text, spans=spans)

    admin = APIRouter(prefix="/admin", tags=["admin"])  # the guard comes with `api`

    @admin.get("/recognisers", summary="Each recogniser: its model downloaded, loaded, its bytes")
    async def recognisers() -> list[RecogniserState]:
        return [speech.state(n) for n in speech.names()]

    @admin.post(
        "/recognisers/{name}/download",
        status_code=202,
        summary="Download a recogniser's pinned model in the background, its adapter's latest round",
    )
    async def download(name: str, body: Download | None = None) -> RecogniserState:
        token = body.github_token.get_secret_value() if body else ""
        try:
            return speech.download(name, token)
        except UnknownRecogniser as e:
            raise HTTPException(404, str(e)) from e
        except (SpeechError, ModelError) as e:
            raise HTTPException(422, str(e)) from e

    @admin.put(
        "/recognisers/{name}/keep",
        summary="Keep a recogniser loaded, or let it go when idle; saved across restarts",
    )
    async def keep(name: str, body: Keep) -> RecogniserState:
        try:
            return await speech.keep(name, body.keep)
        except UnknownRecogniser as e:
            raise HTTPException(404, str(e)) from e

    @admin.put(
        "/recognisers/{name}/languages",
        summary="A recogniser's languages from its next utterance; saved across restarts",
    )
    async def languages(name: str, body: Languages) -> RecogniserState:
        try:
            return speech.set_languages(name, tuple(body.languages))
        except UnknownRecogniser as e:
            raise HTTPException(404, str(e)) from e
        except SpeechError as e:
            raise HTTPException(422, str(e)) from e

    @admin.put(
        "/recognisers/{name}/words",
        summary="Which word fields a recogniser hands the client from its next utterance; saved",
    )
    async def word_fields(name: str, body: WordFields) -> RecogniserState:
        try:
            return speech.set_words(name, body.timestamps, body.probabilities)
        except UnknownRecogniser as e:
            raise HTTPException(404, str(e)) from e
        except SpeechError as e:
            raise HTTPException(422, str(e)) from e

    @admin.delete(
        "/recognisers/{name}", summary="Delete a recogniser's model files; 409 while in use"
    )
    async def remove(name: str) -> Freed:
        try:
            return Freed(freed_bytes=await speech.remove(name))
        except UnknownRecogniser as e:
            raise HTTPException(404, str(e)) from e
        except Busy as e:
            raise HTTPException(409, str(e)) from e
        except SpeechError as e:
            raise HTTPException(422, str(e)) from e

    def replacements() -> Any:
        path = speech.replacements()
        if path is None:
            raise HTTPException(404, "no wordfix postprocess with a list file in [asr]")
        return path

    def entries() -> list[Replacement]:
        found = listed.entries(replacements())
        return [Replacement(canonical=e.canonical, heard=list(e.heard)) for e in found]

    @admin.get("/replacements", summary="The replacement list wordfix applies, entry by entry")
    async def list_replacements() -> list[Replacement]:
        return await asyncio.to_thread(entries)

    @admin.post("/replacements", summary="Add heard forms to a spelling's line, or start one")
    async def add_replacement(req: Replacement) -> list[Replacement]:
        await asyncio.to_thread(listed.add, replacements(), req.canonical, req.heard)
        return await asyncio.to_thread(entries)

    @admin.put(
        "/replacements/{canonical}",
        summary="Replace a spelling's line, or add it; with no heard forms the line goes",
    )
    async def edit_replacement(canonical: str, req: Replacement) -> list[Replacement]:
        entry = listed.Listed(req.canonical, tuple(req.heard))
        await asyncio.to_thread(listed.edit, replacements(), entry, canonical)
        return await asyncio.to_thread(entries)

    @admin.delete(
        "/replacements/{canonical}",
        summary="Drop heard forms from a spelling's line, or the whole line with none given",
    )
    async def remove_replacement(
        canonical: str, heard: Annotated[list[str] | None, Query()] = None
    ) -> list[Replacement]:
        found = await asyncio.to_thread(listed.remove, replacements(), canonical, heard or [])
        if not found:
            raise HTTPException(404, f"no spelling {canonical!r} in the list")
        return await asyncio.to_thread(entries)

    @admin.post("/replacements/reset", summary="Drop the owner's copy: the seed list again")
    async def reset_replacements() -> list[Replacement]:
        await asyncio.to_thread(listed.reset, replacements())
        return await asyncio.to_thread(entries)

    api.include_router(admin)
    return api
