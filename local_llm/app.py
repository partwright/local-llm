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

from .auth import TokenGuard, load_or_create_token
from .config import Config
from .conversation import flatten_tool_references
from .downloads import Downloads, Progress
from .fit import GIB, Fit, estimate, metal_working_set
from .gguf import GgufError, metadata, truncated
from .hub import Hub, HubError
from .launch import argv, server_params
from .live import Live, QueueView, SlotView
from .meter import Timing
from .prompt import PromptRules, RulesStats, append_note, first_turn, strip_notes
from .registry import Capability, Cutoff, ModelEntry, Registry, RegistryError
from .slots import SlotQueue, SlotStore
from .speed import Group, SpeedStats
from .storage import Storage, Usage
from .supervisor import BusyError, LoadError, Status, Supervisor
from .turns import Turns
from .upstream import LlamaClient, Reply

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
HEADER_BYTES, HEADER_MAX = 16 << 20, 128 << 20  # Qwen4's header with its vocabulary: 10.9 MB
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
        default_factory=list, description="Further split parts the model file names"
    )
    args: list[str] = Field(default_factory=list, description="Extra llama-server flags")
    effort: dict[str, str] = Field(default_factory=dict, description=EFFORT_HELP)
    cutoff: CutoffIn | None = None


class UpdateModel(BaseModel):
    effort: dict[str, str] | None = Field(None, description=EFFORT_HELP)
    projector: str | None = Field(None, description=PROJECTOR_HELP)
    cutoff: CutoffIn | None = None


class LoadRequest(BaseModel):
    model: str | None = None  # config.toml's default_model when absent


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
    download: Progress
    fit: Fit | None = Field(None, description="Memory estimate, on a model's addition only")


class LiveStatus(BaseModel):
    loaded: bool
    model: str | None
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
    command: Callable[[ModelEntry], list[str]] | None = None,
    reap_every_s: float = 30.0,
) -> FastAPI:
    """The transports and `command` (argv for a model) stand in for llama-server and Hugging
    Face in tests."""
    registry = Registry(cfg.state / "models.json")
    storage = Storage(cfg.state)
    hub = Hub(hub_transport)
    downloads = Downloads(hub, registry, storage.models_root)
    speed = SpeedStats(cfg.state / "speed.json")
    client = LlamaClient(cfg.upstream, cfg.state / "logs", transport)
    prompt = PromptRules(cfg.state, cfg.state / "logs", cfg.drift_max_distance)
    slots = SlotQueue(cfg.slots)
    storage.slots_dir.mkdir(parents=True, exist_ok=True)  # llama-server will not create it
    store = SlotStore(storage.slots_dir, int(cfg.slot_cache_gb * 2**30))
    build = command or (lambda entry: argv(cfg, entry))

    def ready_entry(name: str) -> ModelEntry:
        entry = registry.get(name)
        if not entry.ready:
            raise RegistryError(f"model {name!r} is not downloaded")
        return entry

    supervisor = Supervisor(
        command=lambda name: build(ready_entry(name)),
        healthy=client.healthy,
        idle_s=cfg.idle_unload_s,
        log_path=cfg.state / "logs" / "serve.out",
        on_stop=slots.forget,
    )

    def record(streams: int, timing: Timing) -> None:
        name = supervisor.model
        if name is None:
            return
        params = server_params(cfg, registry.get(name))
        speed.record(name, params, streams, timing)

    @asynccontextmanager
    async def held() -> AsyncIterator[None]:
        """Background work counts as a request: the server stays loaded until it ends."""
        await supervisor.begin(cfg.default_model)
        try:
            yield
        finally:
            await supervisor.end()

    live = Live(cfg.slots)
    turns = Turns(client, slots, store, record, cfg.prefix_min_chars, held, live)
    guard = Depends(TokenGuard(load_or_create_token(cfg.state / "token")))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        reaper = asyncio.create_task(supervisor.run_reaper(reap_every_s))
        for entry in registry.all():  # a restart cut these downloads short; resume them
            if not entry.ready:
                downloads.start(entry)
        try:
            yield
        finally:
            reaper.cancel()
            await supervisor.unload(
                force=True
            )  # never leave the weights resident behind a dead proxy
            await client.aclose()
            await hub.aclose()

    app = FastAPI(title="local-llm", description=DESCRIPTION, lifespan=lifespan)

    async def claimed(make_reply: Callable[[], Awaitable[Reply]]) -> StreamingResponse:
        """Run one request against llama-server, loading it first if it is unloaded."""
        try:
            await supervisor.begin(cfg.default_model)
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

    async def fit(entry: ModelEntry) -> Fit | None:
        """The memory estimate from the model file's header, read from the hub before download."""
        n, meta = HEADER_BYTES, None
        while meta is None:
            try:
                head = await hub.head(entry.repo, entry.revision, entry.model, n)
            except HubError as e:
                log.warning("model %s: no memory estimate: %s", entry.name, e)
                return None
            try:
                meta = metadata(io.BytesIO(head))
            except GgufError as e:
                if not truncated(e) or len(head) < n or n >= HEADER_MAX:
                    log.warning("model %s: no memory estimate, header unread: %s", entry.name, e)
                    return None
                n *= 2
        working_set = int(cfg.working_set_gb * GIB) if cfg.working_set_gb else metal_working_set()
        try:
            result = estimate(
                meta,
                sum(f.bytes for f in entry.files),
                cfg.kv_type,
                cfg.slots,
                cfg.ctx_per_slot,
                cfg.fit_margin_gb,
                working_set,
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
            loaded=supervisor.loaded() and supervisor.model == entry.name,
            download=downloads.progress(entry),
            fit=None,
        )

    public = APIRouter(tags=[PUBLIC])

    @public.get("/", summary="This list of endpoints and the token rule")
    async def index(request: Request) -> Index:
        return describe(request.app)

    @public.get("/health", summary="The proxy is up; never loads a model")
    async def health() -> Health:
        return Health(status="ok", loaded=supervisor.loaded())

    admin = APIRouter(prefix="/admin", tags=["admin"], dependencies=[guard])

    @admin.get(
        "/status",
        summary="Loaded model, seconds until unload, each slot's state and the queue for one",
    )
    async def status() -> LiveStatus:
        views, queue = await live.view(client if supervisor.loaded() else None)
        return LiveStatus(**supervisor.status(), slots=views, queue=queue)

    @admin.get("/models", summary="Registered models, download progress, which one is loaded")
    async def list_models() -> list[ModelView]:
        return [view(e) for e in registry.all()]

    @admin.post("/models", status_code=202, summary="Register a model and download it")
    async def add_model(req: AddModel) -> ModelView:
        try:
            commit = await hub.commit(req.repo, req.revision)
            beside = [p for p in (req.shard, req.projector) if p]
            files = await hub.describe(req.repo, commit, [req.model, *beside, *req.extra_files])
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
        except HubError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        downloads.start(entry)
        return view(entry).model_copy(update={"fit": await fit(entry)})

    @admin.get("/models/{name}", summary="One model, with its download progress")
    async def get_model(name: str) -> ModelView:
        try:
            return view(registry.get(name))
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @admin.patch(
        "/models/{name}",
        summary="Set how client effort maps to the model's own, its cutoff, or an image encoder",
    )
    async def update_model(name: str, req: UpdateModel) -> ModelView:
        try:
            entry = registry.get(name)
        except RegistryError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        if req.effort is not None:
            entry = await registry.set_effort(name, req.effort)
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

    @admin.delete("/models/{name}", summary="Unregister a model and delete the files only it uses")
    async def delete_model(name: str) -> Freed:
        if supervisor.loaded() and supervisor.model == name:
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
        if supervisor.inflight:
            raise HTTPException(status_code=409, detail="requests in flight")
        slots.forget()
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

    @admin.post("/load", summary="Load a model now, or switch to another; 409 while busy")
    async def load(req: LoadRequest | None = None) -> Status:
        try:
            await supervisor.load((req.model if req else None) or cfg.default_model)
        except BusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except LoadError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return supervisor.status()

    @admin.post("/unload", summary="Free the loaded model's memory now; 409 while busy")
    async def unload() -> Status:
        try:
            await supervisor.unload()
        except BusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return supervisor.status()

    inference = APIRouter(tags=["inference"], dependencies=[guard])

    @inference.get(
        "/v1/models", summary="The registry in the OpenAI shape; never loads llama-server"
    )
    async def openai_models() -> ApiModelList:
        return ApiModelList(data=[ApiModel(id=e.name) for e in registry.all()])

    async def start(
        request: Request, body: dict[str, Any], path: str, note: str | None = None
    ) -> StreamingResponse:
        query = request.url.query

        async def run() -> Reply:
            effort = registry.get(supervisor.model).effort if supervisor.model else {}
            reply = await turns.run(path, query, request.headers, body, effort)
            if note is None or reply.status != 200:
                return reply
            stream = bool(body.get("stream"))
            return Reply(reply.status, reply.headers, append_note(reply.chunks, note, stream))

        return await claimed(run)

    async def generate(request: Request) -> Response:
        """The OpenAI-shaped paths: a model the client names must be one the registry knows, or
        the 404 carries the known names back before any weights load. Anthropic clients (Claude
        Code, Desktop) name their own models and llama-server answers with the loaded one
        whatever it is, so /v1/messages passes its name through unchecked."""
        body: dict[str, Any] = await request.json()
        named = body.get("model")
        if (
            request.url.path != ANTHROPIC_MESSAGES
            and isinstance(named, str)
            and named
            and not registry.has(named)
        ):
            names = [e.name for e in registry.all()]
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "message": (
                            f"Unknown model {named!r}; known models: "
                            f"{', '.join(names) if names else 'none registered'}"
                        ),
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                        "models": names,
                    }
                },
            )
        return await start(request, body, request.url.path)

    async def generate_claude(request: Request) -> StreamingResponse:
        body: dict[str, Any] = await request.json()
        cut = strip_notes(body)
        if cut:
            log.info("%d drift reports cut from the history", cut)
        flattened = flatten_tool_references(body)
        if flattened:
            log.info("%d tool_reference parts sent as text", flattened)
        _, note = prompt.rewrite(body)
        return await start(request, body, "/v1/messages", note if first_turn(body) else None)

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
            lambda: client.forward(request.method, path, query, request.headers, raw or None)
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
    app.include_router(inference)  # last: its catch-all would shadow everything after it
    return app
