"""The HTTP surface: routes wire the parts together; the public index is built from the same
route table that serves requests, so it cannot drift from them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .auth import TokenGuard, load_or_create_token
from .config import Config
from .slots import SlotQueue, SlotStore
from .supervisor import BusyError, LoadError, Status, Supervisor
from .turns import Turns
from .upstream import LlamaClient, Reply
from .weights import WeightFile, list_weights

PUBLIC = "public"  # the tag that exempts a route from the token
GENERATION_PATHS = {
    "/v1/chat/completions": "OpenAI chat completion",
    "/v1/responses": "OpenAI Responses (reshaped for llama-server's parser)",
    "/v1/completions": "OpenAI text completion",
    "/completion": "llama.cpp native completion",
    "/v1/messages": "Anthropic Messages",
}
TOKEN_RULE = (
    "Callers through tailscale serve send the token from .cache/token as "
    "`Authorization: Bearer <token>` or `x-api-key: <token>`; callers on this machine need none."
)
DESCRIPTION = (
    "Qwen4 on llama-server behind a slot proxy: each conversation's state is saved to SSD "
    "between turns, the weights load on the first request and unload after the idle time."
)


class LoadRequest(BaseModel):
    quant: str | None = None  # serve.sh's choice: q4 or q8; config.toml's quant when absent


class Health(BaseModel):
    status: str
    loaded: bool


class Endpoint(BaseModel):
    method: str
    path: str
    summary: str
    token: bool


class Index(BaseModel):
    service: str
    description: str
    token: str
    endpoints: list[Endpoint]
    other_paths: str
    openapi: str
    docs: str


class Models(BaseModel):
    models: list[WeightFile]


def describe(app: FastAPI) -> Index:
    endpoints = [
        Endpoint(
            method=method.upper(),
            path=path,
            summary=op.get("summary", ""),
            token=PUBLIC not in op.get("tags", []),
        )
        for path, ops in app.openapi()["paths"].items()
        for method, op in ops.items()
    ]
    return Index(
        service=app.title,
        description=app.description,
        token=TOKEN_RULE,
        endpoints=endpoints,
        other_paths="Any other path is forwarded to llama-server as is; token rule applies.",
        openapi=app.openapi_url or "",
        docs=app.docs_url or "",
    )


def create_app(
    cfg: Config,
    transport: httpx.AsyncBaseTransport | None = None,
    command: Callable[[str], list[str]] | None = None,
    reap_every_s: float = 30.0,
) -> FastAPI:
    """`transport` and `command` stand in for llama-server in tests."""
    client = LlamaClient(cfg.upstream, cfg.cache / "logs", transport)
    slots = SlotQueue(cfg.slots)
    store = SlotStore(cfg.cache / "slots", int(cfg.slot_cache_gb * 2**30))
    supervisor = Supervisor(
        command=command or (lambda quant: [str(cfg.root / "serve.sh"), quant, str(cfg.slots)]),
        healthy=client.healthy,
        idle_s=cfg.idle_unload_s,
        env=cfg.env,
        log_path=cfg.cache / "logs" / "serve.out",
        on_stop=slots.forget,
    )
    turns = Turns(client, slots, store)
    guard = Depends(TokenGuard(load_or_create_token(cfg.cache / "token")))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        reaper = asyncio.create_task(supervisor.run_reaper(reap_every_s))
        try:
            yield
        finally:
            reaper.cancel()
            await supervisor.unload(
                force=True
            )  # never leave the weights resident behind a dead proxy
            await client.aclose()

    app = FastAPI(title="local-llm", description=DESCRIPTION, lifespan=lifespan)

    async def claimed(make_reply: Callable[[], Awaitable[Reply]]) -> StreamingResponse:
        """Run one request against llama-server, loading it first if it is unloaded."""
        try:
            await supervisor.begin(cfg.quant)
        except LoadError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        try:
            reply = await make_reply()
        except BaseException:
            await supervisor.end()
            raise

        async def body() -> AsyncIterator[bytes]:
            try:
                async for chunk in reply.chunks:
                    yield chunk
            finally:
                await asyncio.shield(supervisor.end())

        return StreamingResponse(body(), status_code=reply.status, headers=reply.headers)

    public = APIRouter(tags=[PUBLIC])

    @public.get("/", summary="This list of endpoints and the token rule")
    async def index(request: Request) -> Index:
        return describe(request.app)

    @public.get("/health", summary="The proxy is up; never loads the model")
    async def health() -> Health:
        return Health(status="ok", loaded=supervisor.loaded())

    admin = APIRouter(prefix="/admin", tags=["admin"], dependencies=[guard])

    @admin.get("/status", summary="Loaded or not, requests in flight, seconds until unload")
    async def status() -> Status:
        return supervisor.status()

    @admin.get("/models", summary="Weight files on disk, their sizes, which ones are loaded")
    async def models() -> Models:
        return Models(models=list_weights(cfg.cache / "models", await supervisor.files_in_use()))

    @admin.post("/load", summary="Load the weights now, or switch quant; 409 while busy")
    async def load(req: LoadRequest | None = None) -> Status:
        try:
            await supervisor.load((req.quant if req else None) or cfg.quant)
        except BusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except LoadError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return supervisor.status()

    @admin.post("/unload", summary="Free the weights' memory now; 409 while busy")
    async def unload() -> Status:
        try:
            await supervisor.unload()
        except BusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return supervisor.status()

    inference = APIRouter(tags=["inference"], dependencies=[guard])

    async def generate(request: Request) -> StreamingResponse:
        body: dict[str, Any] = await request.json()
        url = request.url
        return await claimed(lambda: turns.run(url.path, url.query, request.headers, body))

    for path, what in GENERATION_PATHS.items():
        inference.add_api_route(
            path, generate, methods=["POST"], summary=f"{what}, on a slot restored from SSD"
        )

    @inference.api_route(
        "/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], include_in_schema=False
    )
    async def passthrough(request: Request, path: str) -> StreamingResponse:
        raw = await request.body()
        url = request.url
        return await claimed(
            lambda: client.forward(
                request.method, url.path, url.query, request.headers, raw or None
            )
        )

    app.include_router(public)
    app.include_router(admin)
    app.include_router(inference)  # last: its catch-all would shadow everything after it
    return app
