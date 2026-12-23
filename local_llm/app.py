"""The HTTP surface: routes wire the parts together; the public index is built from the same
route table that serves requests, so it cannot drift from them."""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .asr.routes import router as speech_router
from .asr.speech import Speech
from .auth import TokenGuard, load_or_create_token
from .backends import Backend, Backends
from .budget import GIB
from .catalogue import Catalogue, CatalogueError, Hit, split_parts
from .config import Config
from .conversation import flatten_tool_references
from .downloads import Downloads, Progress
from .fit import Fit, estimate
from .gguf import GgufError, architecture_read, metadata
from .hub import Hub, HubError
from .kept import Kept
from .live import QueueView, SlotView
from .plugins import Kind, Plugins
from .plugins import build as build_seam
from .prompt import PromptRules, RulesStats, append_note, first_turn, strip_notes
from .reading.readers import Readers
from .reading.routes import router as reading_router
from .registry import Capability, Cutoff, ModelEntry, Registry, RegistryError, RemoteFile
from .speed import Group, SpeedStats
from .storage import Storage, Usage
from .supervisor import BusyError, LoadError
from .upstream import Reply

log = logging.getLogger(__name__)
PUBLIC = "public"  # the tag that exempts a route from the token
ANTHROPIC_MESSAGES = "/v1/messages"  # Anthropic clients name their own models: never checked
GENERATION_PATHS = {
    "/v1/chat/completions": "OpenAI chat completion",
    "/v1/responses": "OpenAI Responses (reshaped for llama-server's parser)",
    "/v1/completions": "OpenAI text completion",
    "/completion": "llama.cpp native completion",
    ANTHROPIC_MESSAGES: "Anthropic Messages",
}
CLAUDE = "/claude"  # Claude Code's base URL: its Anthropic extensions reshaped for llama-server
TOKEN_RULE = (
    "Callers through tailscale serve send the token from ~/.config/partlab/local-llm/token as "
    "`Authorization: Bearer <token>` or `x-api-key: <token>`; callers on this machine need none."
)
EFFORT_HELP = (
    'Client effort renamed to one the chat template knows, such as {"medium": "high"}; '
    "applied to output_config.effort, reasoning_effort and reasoning.effort"
)
PROJECTOR_HELP = (
    "The image encoder GGUF in the same repo, such as mmproj-F16.gguf, loaded with --mmproj; "
    "without it llama-server refuses image input"
)
# The architecture's keys precede the vocabulary (Qwen4's header in full: 10.9 MB), so the first
# read stops at them; a header that puts them later doubles the read up to the cap.
HEADER_BYTES, HEADER_MAX = 4 << 20, 128 << 20
MONTH = r"^\d{4}-(0[1-9]|1[0-2])$"
CUTOFF_HELP = (
    "Where the dates come from: the maker's statement, or how they were estimated when it "
    "publishes none"
)
DESCRIPTION = (
    "GGUF models on llama-server behind a slot proxy: each conversation's state is saved to SSD "
    "between turns, the weights load on the first request and unload after the idle time."
)


class CutoffIn(BaseModel):
    earliest: str = Field(pattern=MONTH, description="First month the data may end, YYYY-MM")
    latest: str = Field(pattern=MONTH, description="Last month it may end; the same if stated")
    basis: str = Field(description=CUTOFF_HELP)


class AddModel(BaseModel):
    name: str = Field(description="Registry name, used by /admin/load and as the model alias")
    repo: str = Field(description="Hugging Face repo id, such as unsloth/Qwen4-35B-A3B-GGUF")
    revision: str = Field("main", description="Branch, tag or commit; pinned to its commit")
    model: str = Field(description="Path of the first GGUF file in the repo")
    shard: str | None = Field(None, description="A tensor file loaded beside it (--shard)")
    projector: str | None = Field(None, description=PROJECTOR_HELP)
    extra_files: list[str] = Field(
        default_factory=list,
        description="Further files to download beside it; a split model's parts come on their own",
    )
    args: list[str] = Field(default_factory=list, description="Extra llama-server flags")
    effort: dict[str, str] = Field(default_factory=dict, description=EFFORT_HELP)
    cutoff: CutoffIn | None = None


class UpdateModel(BaseModel):
    effort: dict[str, str] | None = Field(None, description=EFFORT_HELP)
    args: list[str] | None = Field(
        None, description="Its llama-server flags in place of the old ones, from its next load"
    )
    projector: str | None = Field(None, description=PROJECTOR_HELP)
    cutoff: CutoffIn | None = None


class LoadRequest(BaseModel):
    model: str | None = None  # config.toml's default_model when absent


class Health(BaseModel):
    status: str
    loaded: bool = Field(description="Whether the default model is loaded")
    models: list[str] = Field(description="Every loaded model")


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


class Keep(BaseModel):
    keep: bool


class ModelView(BaseModel):
    name: str
    repo: str
    revision: str
    model: str
    shard: str | None
    args: list[str]
    effort: dict[str, str]
    capabilities: list[Capability]
    cutoff: Cutoff | None
    loaded: bool
    kept: bool = Field(description="Held loaded: the config's keep_loaded, or as last set by PUT")
    download: Progress
    fit: Fit | None = Field(None, description="Memory estimate, on a model's addition only")


class VettedView(BaseModel):
    name: str
    repo: str
    revision: str
    model: str
    args: list[str]
    capabilities: list[Capability]
    total_bytes: int
    registered: bool = Field(description="Whether the registry holds a model by this name")


class PickView(BaseModel):
    name: str = Field(description="A registry name from the file's stem; any other will do")
    repo: str
    revision: str
    model: str = Field(description="The file --model gets: a split model's first part")
    files: list[RemoteFile]
    fit: Fit | None


class LiveStatus(BaseModel):
    loaded: bool
    model: str | None
    kept: bool
    pid: int | None
    inflight: int
    idle_s: int
    unload_in_s: int | None
    slots: list[SlotView]
    queue: list[QueueView]


class Freed(BaseModel):
    freed_bytes: int


class ApiModel(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "local-llm"


class ApiModelList(BaseModel):
    object: str = "list"
    data: list[ApiModel]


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
        other_paths=(
            f"Any other path is forwarded to llama-server as is, {CLAUDE}/<path> as /<path>; "
            "token rule applies."
        ),
        openapi=app.openapi_url or "",
        docs=app.docs_url or "",
    )


def create_app(
    cfg: Config,
    transport: httpx.AsyncBaseTransport | None = None,
    hub_transport: httpx.AsyncBaseTransport | None = None,
    reap_every_s: float = 30.0,
    plugins: Plugins | None = None,
) -> FastAPI:
    """The transports stand in for llama-server and Hugging Face in tests; `plugins` replace
    the seams config names (a test's engine starts a stand-in process). Raises when a seam cannot
    load."""
    plugins = plugins or Plugins()
    budget = (plugins.budget or build_seam(Kind.BUDGET, cfg.seams.get(Kind.BUDGET))).bytes()
    engine = plugins.engine or build_seam(Kind.ENGINE, cfg.seams.get(Kind.ENGINE))
    progress = plugins.progress or build_seam(Kind.PROGRESS, cfg.seams.get(Kind.PROGRESS))
    prefix = plugins.prefix or build_seam(Kind.PREFIX, cfg.seams.get(Kind.PREFIX))
    log.info("memory budget %.1f GiB", budget / GIB)
    registry = Registry(cfg.state / "models.json")
    storage = Storage(cfg.state)
    hub = Hub(hub_transport, cfg.catalogue.hosts)
    catalogue = Catalogue(cfg.catalogue, hub)
    downloads = Downloads(hub, registry, storage.models_root)
    speed = SpeedStats(cfg.state / "speed.json")
    prompt = PromptRules(cfg.state, cfg.state / "logs", cfg.drift_max_distance)
    kept = Kept(cfg.state)
    backends = Backends(cfg, registry, speed, engine, progress, prefix, transport, kept=kept)
    speech = Speech(cfg.asr, cfg.state, plugins, hub_transport, kept)
    readers = Readers(cfg.reading, cfg.state, hub_transport, plugins.reading)

    guard = Depends(TokenGuard(load_or_create_token(cfg.state / "token")))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Also loads the kept models, in the background: the proxy answers meanwhile.
        tending = asyncio.create_task(backends.run(reap_every_s))
        warming = asyncio.create_task(speech.load_kept())
        for entry in registry.all():  # a restart cut these downloads short; resume them
            if not entry.ready:
                downloads.start(entry)
        try:
            yield
        finally:
            tending.cancel()
            warming.cancel()
            # never leave the weights resident behind a dead proxy
            await backends.unload(force=True)
            await backends.aclose()
            await speech.aclose()
            await readers.aclose()
            await hub.aclose()

    app = FastAPI(title="local-llm", description=DESCRIPTION, lifespan=lifespan)

    async def claimed(
        name: str, make_reply: Callable[[Backend], Awaitable[Reply]]
    ) -> StreamingResponse:
        """Run one request against the model's llama-server, loading it first if it is down."""
        try:
            backend = await backends.begin(name)
        except BusyError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except (LoadError, RegistryError) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        try:
            reply = await make_reply(backend)
        except BaseException:
            await backends.end(name)
            raise

        async def body() -> AsyncIterator[bytes]:
            try:
                async for chunk in reply.chunks:
                    yield chunk
            finally:
                await asyncio.shield(backends.end(name))

        return StreamingResponse(body(), status_code=reply.status, headers=reply.headers)

    async def fit(entry: ModelEntry) -> Fit | None:
        """The memory estimate from the model file's header, read from the hub before download."""
        n = HEADER_BYTES
        while True:
            try:
                head = await hub.head(entry.repo, entry.revision, entry.model, n)
            except HubError as e:
                log.warning("model %s: no memory estimate: %s", entry.name, e)
                return None
            try:
                meta = metadata(io.BytesIO(head), partial=True)
            except GgufError as e:
                log.warning("model %s: no memory estimate, header unread: %s", entry.name, e)
                return None
            if architecture_read(meta):
                break
            if len(head) < n or n >= HEADER_MAX:
                log.warning("model %s: no memory estimate, no architecture keys", entry.name)
                return None
            n *= 2
        server = cfg.server(entry.name)
        try:
            result = estimate(
                meta,
                sum(f.bytes for f in entry.files),
                server.kv_type,
                server.slots,
                server.ctx_per_slot,
                cfg.fit_margin_gb,
                budget,
                entry.args,
            )
        except (KeyError, TypeError, ValueError) as e:
            log.warning("model %s: no memory estimate, header lacks %s", entry.name, e)
            return None
        if result.warning:
            log.warning("model %s %s (see [fit] in config.toml)", entry.name, result.warning)
        return result

    def view(entry: ModelEntry) -> ModelView:
        return ModelView(
            name=entry.name,
            repo=entry.repo,
            revision=entry.revision,
            model=entry.model,
            shard=entry.shard,
            args=entry.args,
            effort=entry.effort,
            capabilities=entry.capabilities(),
            cutoff=entry.cutoff,
            loaded=backends.is_loaded(entry.name),
            kept=entry.name in backends.kept(),
            download=downloads.progress(entry),
            fit=None,
        )

    public = APIRouter(tags=[PUBLIC])

    @public.get("/", summary="This list of endpoints and the token rule")
    async def index(request: Request) -> Index:
        return describe(request.app)

    @public.get("/health", summary="The proxy is up; never loads a model")
    async def health() -> Health:
        return Health(
            status="ok",
            loaded=backends.is_loaded(cfg.default_model),
            models=[b.name for b in backends.loaded()],
        )

    admin = APIRouter(prefix="/admin", tags=["admin"], dependencies=[guard])

    @admin.get(
        "/status",
        summary="Each model loaded or kept: seconds until unload, its slots and their queue",
    )
    async def status() -> list[LiveStatus]:
        return [await live_status(b) for b in backends.all() if b.loaded() or b.server.keep_loaded]

    async def live_status(backend: Backend) -> LiveStatus:
        views, queue = await backend.live.view(backend.client if backend.loaded() else None)
        return LiveStatus(
            **backend.supervisor.status(),
            kept=backend.server.keep_loaded,
            slots=views,
            queue=queue,
        )

    @admin.get("/models", summary="Registered models, download progress, which one is loaded")
    async def list_models() -> list[ModelView]:
        return [view(e) for e in registry.all()]

    @admin.post("/models", status_code=202, summary="Register a model and download it")
    async def add_model(req: AddModel) -> ModelView:
        try:
            commit = await hub.commit(req.repo, req.revision)
            beside = [p for p in (req.shard, req.projector) if p]
            paths = dict.fromkeys([*split_parts(req.model), *beside, *req.extra_files])
            files = await hub.describe(req.repo, commit, list(paths))
            entry = ModelEntry(
                req.name,
                req.repo,
                commit,
                req.model,
                req.shard,
                req.args,
                files,
                effort=req.effort,
                projector=req.projector,
                cutoff=req.cutoff and Cutoff(**req.cutoff.model_dump()),
            )
            await registry.add(entry)
        except RegistryError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except (HubError, CatalogueError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        downloads.start(entry)
        return view(entry).model_copy(update={"fit": await fit(entry)})

    @admin.get("/catalogue", summary="This platform's vetted models, pinned in its config")
    async def list_vetted() -> list[VettedView]:
        return [
            VettedView(
                name=e.name,
                repo=e.repo,
                revision=e.revision,
                model=e.model,
                args=e.args,
                capabilities=e.capabilities(),
                total_bytes=sum(f.bytes for f in e.files),
                registered=registry.has(e.name),
            )
            for e in catalogue.vetted()
        ]

    @admin.post(
        "/catalogue/{name}", status_code=202, summary="Register a vetted model and download it"
    )
    async def add_vetted(name: str) -> ModelView:
        try:
            entry = catalogue.get(name)
            await registry.add(entry)
        except CatalogueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except RegistryError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        downloads.start(entry)
        return view(entry).model_copy(update={"fit": await fit(entry)})

    @admin.get("/catalogue/search", summary="Hugging Face's GGUF repos for a query, one request")
    async def search(q: str, limit: int | None = None) -> list[Hit]:
        try:
            return await catalogue.search(q, limit)
        except HubError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e

    @admin.get(
        "/catalogue/pick",
        summary="A search hit's file to run and its memory estimate; POST /admin/models adds it",
    )
    async def pick(repo: str, commit: str) -> PickView:
        try:
            entry = await catalogue.pick(repo, commit)
        except (HubError, CatalogueError) as e:
            raise HTTPException(status_code=502, detail=str(e)) from e
        if entry is None:
            quants = ", ".join(cfg.catalogue.quants)
            raise HTTPException(status_code=404, detail=f"{repo}: no top-level GGUF in {quants}")
        return PickView(
            name=entry.name,
            repo=repo,
            revision=commit,
            model=entry.model,
            files=entry.files,
            fit=await fit(entry),
        )

    @admin.get("/models/{name}", summary="One model, with its download progress")
    async def get_model(name: str) -> ModelView:
        try:
            return view(registry.get(name))
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @admin.patch(
        "/models/{name}",
        summary="Set how client effort maps to the model's own, its flags, cutoff or image encoder",
    )
    async def update_model(name: str, req: UpdateModel) -> ModelView:
        try:
            entry = registry.get(name)
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        if req.effort is not None:
            entry = await registry.set_effort(name, req.effort)
        if req.args is not None:
            entry = await registry.set_args(name, req.args)
            log.info("model %s: flags %s, from its next load", name, req.args)
        if req.cutoff is not None:
            entry = await registry.set_cutoff(name, Cutoff(**req.cutoff.model_dump()))
        if req.projector is not None and req.projector != entry.projector:
            if downloads.busy(name):
                raise HTTPException(status_code=409, detail=f"{name} is still downloading")
            try:
                [file] = await hub.describe(entry.repo, entry.revision, [req.projector])
            except HubError as e:
                raise HTTPException(status_code=422, detail=str(e)) from e
            entry = await registry.set_projector(name, file)
            log.info("model %s: projector %s, downloading", name, req.projector)
            downloads.start(entry)
        return view(entry)

    @admin.put(
        "/models/{name}/keep",
        summary="Hold a model loaded, loading it now, or let it go when idle; saved across restarts",
    )
    async def keep_model(name: str, req: Keep) -> ModelView:
        try:
            entry = registry.get(name)
            await backends.keep(name, req.keep)
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except (BusyError, LoadError) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return view(entry)

    @admin.delete("/models/{name}", summary="Unregister a model and delete the files only it uses")
    async def delete_model(name: str) -> Freed:
        if backends.is_loaded(name):
            raise HTTPException(status_code=409, detail=f"{name} is loaded; unload it first")
        try:
            await downloads.cancel(name)
            entry = await registry.remove(name)
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        freed = await asyncio.to_thread(storage.remove_model_files, entry, registry.all())
        return Freed(freed_bytes=freed)

    @admin.get("/storage", summary="Disk taken per model, by unclaimed files and by the cache")
    async def get_storage() -> Usage:
        return await asyncio.to_thread(storage.usage, registry.all())

    @admin.delete("/cache", summary="Delete saved conversation states; 409 while busy")
    async def clear_cache() -> Freed:
        if any(b.supervisor.inflight for b in backends.all()):
            raise HTTPException(status_code=409, detail="requests in flight")
        for backend in backends.all():
            backend.slots.forget()
        return Freed(freed_bytes=await asyncio.to_thread(storage.clear_slots))

    @admin.get("/speed", summary="Prefill and decode tokens/s by model, parameters, load, context")
    async def get_speed(model: str | None = None) -> list[Group]:
        return speed.summary(model)

    @admin.get(
        "/prompt",
        summary="Claude prompt rules by client version: requests rewritten, drifted, last report",
    )
    async def get_prompt() -> list[RulesStats]:
        return prompt.stats()

    @admin.post(
        "/load",
        summary="Load a model now, unloading another not kept loaded; 409 while that one is busy",
    )
    async def load(req: LoadRequest | None = None) -> LiveStatus:
        name = (req.model if req else None) or cfg.default_model
        try:
            backend = await backends.load(name)
        except BusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except (LoadError, RegistryError) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return await live_status(backend)

    @admin.post(
        "/unload",
        summary="Free a model's memory now, or every loaded model's; 409 while busy. A kept one "
        "comes back unless inside an unload window",
    )
    async def unload(req: LoadRequest | None = None) -> list[LiveStatus]:
        try:
            await backends.unload(req.model if req else None)
        except BusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return [await live_status(b) for b in backends.all()]

    inference = APIRouter(tags=["inference"], dependencies=[guard])

    @inference.get(
        "/v1/models", summary="The registry in the OpenAI shape; never loads llama-server"
    )
    async def openai_models() -> ApiModelList:
        return ApiModelList(data=[ApiModel(id=e.name) for e in registry.all()])

    async def start(
        request: Request, body: dict[str, Any], path: str, name: str, note: str | None = None
    ) -> StreamingResponse:
        query = request.url.query

        async def run(backend: Backend) -> Reply:
            effort = registry.get(backend.name).effort
            reply = await backend.turns.run(path, query, request.headers, body, effort)
            if note is None or reply.status != 200:
                return reply
            stream = bool(body.get("stream"))
            return Reply(reply.status, reply.headers, append_note(reply.chunks, note, stream))

        return await claimed(name, run)

    async def generate(request: Request) -> Response:
        """The OpenAI-shaped paths go to the model the client names, loading it if needed; an
        unknown one gets a 404 with the known and loaded names before any weights load. No name,
        or an Anthropic client's own (Claude Code, Desktop), goes to the default model."""
        body: dict[str, Any] = await request.json()
        named = body.get("model")
        if request.url.path == ANTHROPIC_MESSAGES or not isinstance(named, str) or not named:
            return await start(request, body, request.url.path, cfg.default_model)
        if not registry.has(named):
            names = [e.name for e in registry.all()]
            loaded = [b.name for b in backends.loaded()]
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "message": (
                            f"Unknown model {named!r}; known models: "
                            f"{', '.join(names) if names else 'none registered'}; loaded: "
                            f"{', '.join(loaded) if loaded else 'none'}"
                        ),
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                        "models": names,
                        "loaded": loaded,
                    }
                },
            )
        return await start(request, body, request.url.path, named)

    async def generate_claude(request: Request) -> StreamingResponse:
        body: dict[str, Any] = await request.json()
        cut = strip_notes(body)
        if cut:
            log.info("%d drift reports cut from the history", cut)
        flattened = flatten_tool_references(body)
        if flattened:
            log.info("%d tool_reference parts sent as text", flattened)
        _, note = prompt.rewrite(body)
        note = note if first_turn(body) else None
        return await start(request, body, "/v1/messages", cfg.default_model, note)

    for path, what in GENERATION_PATHS.items():
        inference.add_api_route(
            path, generate, methods=["POST"], summary=f"{what}, on a slot restored from SSD"
        )

    inference.add_api_route(
        f"{CLAUDE}/v1/messages",
        generate_claude,
        methods=["POST"],
        summary="Anthropic Messages from Claude Code: system prompt by rules, tool_reference as text",
    )

    async def forward(request: Request, path: str) -> StreamingResponse:
        raw = await request.body()
        query = request.url.query
        return await claimed(
            cfg.default_model,
            lambda b: b.client.forward(request.method, path, query, request.headers, raw or None),
        )

    @inference.api_route(
        CLAUDE + "/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], include_in_schema=False
    )
    async def claude_passthrough(request: Request, path: str) -> StreamingResponse:
        return await forward(request, "/" + path)

    @inference.api_route(
        "/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], include_in_schema=False
    )
    async def passthrough(request: Request, path: str) -> StreamingResponse:
        return await forward(request, request.url.path)

    app.include_router(public)
    app.include_router(admin)
    app.include_router(speech_router(speech, guard))
    app.include_router(reading_router(readers, guard))
    app.include_router(inference)  # last: its catch-all would shadow everything after it
    return app
