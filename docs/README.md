# local-llm

Qwen4-35B-A3B and Qwen3.6-35B-A3B on a MacBook Pro M2 Max (64 GB) under llama.cpp's `llama-server`,
one server per model, shared by many agent clients through a slot proxy, optionally reachable from
Kubernetes pods through a reverse tunnel. Built to serve opencode sandboxes as an eval arm; nothing
in it is opencode-only except the Responses-API reshaping in the proxy.

```
tailnet devices ──► tailscale serve :443 ──┐  (token required)
this Mac ─────────────────────────────────┼─► local_llm :11434 ─┬─► llama-server :11435 ──► GPU
pods ──► Service ──► chisel pod ══ tunnel ═┘   (slot queues,     │    Qwen4, 1 slot x 128k,
                                                state on SSD,     │    loaded on demand, 26 GB
                                                a server per      └─► llama-server :11436
                                                model)                 Qwen3.6, 1 slot x 32k,
                                                                       kept loaded, 21.7 GB
```

## Run

```
partlab deploy local-llm:work   # build LocalLLM.app here, rsync it to the second Mac, reinstall, health
curl -X POST localhost:11434/admin/models -H 'Content-Type: application/json' -d @model.json
./check.sh                      # ruff, pyright, pytest against a fake llama-server; no model
uv run python probes/restore.py # model loaded: PASS = llama-server reuses a restored slot
RELAY_NS=<namespace> ./relay.sh up   # only for pods: Docker running, kubectl logged in
```

`model.json` names the model, its Hugging Face repo, revision, model file, optional `--shard` file,
optional `projector` and llama-server flags; the Qwen4 entries are in `GET /admin/models`, each with
the `capabilities` llama-server gives it. The projector is the image encoder llama.cpp keeps out of
the model GGUF (`mmproj-F16.gguf`, 0.9 GB for Qwen4), loaded with `--mmproj`: without it the model
reads text only, whatever its card says, and an image gets a 500. `PATCH /admin/models/<name>` with
`{"projector": "..."}` adds one to a registered model; only the new file downloads; `{"args":
[...]}` replaces its llama-server flags from its next load; `{"cutoff": {"earliest", "latest",
"basis"}}` records the training cutoff. `config.toml` sets the default model, slots, context, KV
type, idle unload (15 min) and the slot cache budget, and each model's own values under
`[models.<name>]`; a `config.toml` in the state directory overrides it key by key and survives a
redeploy. Restart the agent after editing it (`launchctl kickstart -k
gui/$(id -u)/local-llm.proxy`). Logs: `logs/proxy.log` in the state directory (turns with their
timings, loads, refusals), `server-<model>.log` (llama-server). Changing the KV type invalidates the
slot files: `DELETE /admin/cache`.

## Endpoints

`GET /` lists every endpoint, whether it needs the token, and the token rule, without a token;
`/openapi.json` and `/docs` describe the same routes, from the same route table. Generation paths
(OpenAI, Responses, Anthropic Messages) run on a slot restored from SSD. The OpenAI-shaped paths go
to the model the client names, loading it first if it is down (seconds when the files are in the
page cache, longer cold); an unknown name gets a 404 carrying the known and the loaded names, before
any weights load. No name, and an Anthropic client's own (Claude Code, Desktop), go to the default
model. `/health` says whether the default model is loaded, which the launchers' warm start reads,
and lists every loaded one. `GET /v1/models` lists the registry in the OpenAI shape and never loads
llama-server; any other path is forwarded to llama-server as is.

- **Adding a model estimates its memory** from the model file's GGUF header, read from the hub
  before the download (Qwen4's is 10.9 MB with its vocabulary): KV per token is attention layers
  (recurrent and next-token layers left out) x KV heads x (key + value length) x the KV type's
  bytes, times slots and context, plus every weight file and `[fit] margin_gb`, against the host's
  `[budget]` ([seams](design.md#seams-and-platforms)): Metal's `recommendedMaxWorkingSetSize` on the
  Mac. Past it, the reply's `fit.warning` and the log say so; the model is added anyway. Qwen4's
  header gives 20 KiB a token in f16, as [design.md](design.md) has it; `qwen4-q4` comes to 40.2 GiB
  of 51.8, while `qwen4-q8` warns at 64.5 although it runs, since its engram stays on the CPU and
  the estimate counts it as GPU memory.
- **Models** live in `models.json`, which only the proxy writes (atomically; a hand edit while it
  runs is lost). Adding one pins the revision to its commit and downloads in the background,
  resuming after a restart; a file counts once its sha256 matches the hub's, since a download of the
  right size was corrupt twice. A split model (`-00001-of-0000N.gguf`) is named by its first part;
  the rest download with it. Deleting one removes the files no other model uses; a loaded model must
  be unloaded first.
- **Catalogue.** `GET /admin/catalogue` lists the platform's vetted models (the overlay's
  `[catalogue] vetted` file, such as [android.toml](../platforms/catalogue/android.toml)), each
  pinned to a commit and every file's sha256; `POST /admin/catalogue/<name>` registers one and
  downloads it with no Hugging Face API call. Beyond them, `GET /admin/catalogue/search?q=` is one
  search request (parameters, context, whether the template takes tools, licence), and `GET
  /admin/catalogue/pick?repo=&commit=` reads one hit's file list, picks the first of `[catalogue]
  quants` at the repo's top (never `mmproj` or `mtp`), and returns its files and memory estimate for
  `POST /admin/models`. Every request and redirect goes only to `[catalogue] hosts`.
- **Models side by side.** Each loaded model has its own llama-server, port (from `[server] port`
  up), slot queue and slot folder (`slots/<model>/`). A model with `keep_loaded` loads when the
  proxy starts and again whenever it is found down, beside any other; it unloads for idleness only
  inside its `unload_windows`. A model not kept replaces any other not kept, refused with 409/503
  while that one has requests in flight. Measured 2026-12-21 with Qwen4 (1 slot x 128k) and Qwen3.6
  (2 x 128k) both loaded: 26.2 and 22.0 GB resident, no swap; decode 49.4 and 61.5 tok/s each
  alone, 30.0 and 34.9 while both generate, since they share the memory bandwidth. Qwen3.6 at 1 slot
  x 32k: 21.7 GB, the window barely costs memory. `POST /admin/load {"model"}` loads one now, `POST
  /admin/unload {"model"}` frees one, or every loaded one without a name. `PUT
  /admin/models/<name>/keep {"keep"}` sets `keep_loaded` at runtime, over the config, and loads the
  model now; the choice lives in the state's `kept.json`, so a restart or deploy keeps it. Two big
  models kept are never swapped out for each other: what fits is the caller's to judge.
- **Status** (`GET /admin/status`) lists each loaded or kept model; per model, each slot live:
  restoring, queued (sent, not yet started by llama-server), prefilling with percent and tokens/s,
  decoding with tokens/s, saving, or idle, and whether it runs a turn or a prefix; plus the turns
  waiting for a slot. The proxy's own phase comes from its turns; the rest from llama-server's
  `/slots` (`n_prompt_tokens`, `n_prompt_tokens_processed`, `n_decoded` at b12977, no timings),
  asked only while loaded. The prompt's total is counted once a turn on demand through
  llama-server's `input_tokens` and `count_tokens` routes; rates run from when the request was sent
  and from the first streamed token, so a non-streamed turn shows no decode rate. llama-server
  answers `/slots` between prompt batches, so the call can wait one batch.
- **Storage** reports disk per model, weight files no model claims, and the slot cache, which
  `DELETE /admin/cache` empties (refused while a turn runs, since a turn may be restoring).
- **Speed** comes from llama-server's `timings` (every streamed reply and non-streamed Chat and
  Messages); a non-streamed Responses reply has none, so the proxy times the stream itself (first
  delta, last chunk) and marks the group `measured`. Turns are reduced as they finish into token and
  time sums per model, server parameters (slots, context, KV type, flags), source, peak concurrent
  streams and context bucket: `speed.json` is that dict, replaced atomically after each turn. Sums
  make adding a turn exact and a rate total tokens over total time; a mean of per-turn rates would
  weigh a 10-token reply like a 10k-token one. The price: history cannot be regrouped and per-turn
  spread is gone.

- **Reading**: `POST /v1/ocr` reads a picture's text, `POST /v1/ner` finds a text's names, places
  and documents, both on small ONNX models pinned like the speech models; `GET /admin/readers`
  ([reading.md](reading.md)).

**Access.** The proxy listens on loopback only. `tailscale serve` publishes it to tailnet devices as
`https://<machine>.<tailnet>.ts.net`, never to the internet (that would be funnel) or the LAN.
Requests through serve carry `X-Forwarded-For` and must present the token in `token` in the state
directory as `Authorization: Bearer` or `x-api-key`; local callers, the cluster relay included, need
none. An Anthropic client points `ANTHROPIC_BASE_URL` at the URL with the token as its key; Claude
Code and Desktop at `<URL>/claude` ([design](design.md)). Claude Desktop ignores the variable:
[claude-local](../../claude-local/docs/README.md).

## Deploy

`ship.sh` downloads `LocalLLM-macos-arm64.tar.gz` from the release `v<pyproject version>`, built by
CI with `dist.sh --public` ([releases](releases.md)), checks it against `SHA256SUMS`, renders the
owner's context into its rules with `context.sh`, and rsyncs over ssh to the `day` alias (user and
key in `~/.ssh/config`); the app's own `install.sh` signs it ad hoc, writes the LaunchAgents,
restarts the proxy and waits for `/health`. `ship.sh --local` builds with `dist.sh` here instead
(arm64 macOS), for a commit no release carries; an unreachable release exits 77. A host gets an app,
never a checkout: nothing to `uv sync`, no Homebrew llama.cpp to upgrade under the measurements.

- **Inside LocalLLM.app** (~97 MB): uv's standalone CPython 3.14 without tkinter, idle and tests;
  the locked runtime packages under `Resources/app/site`; the proxy, compiled at build since the app
  must not write into itself; llama.cpp's own macOS release at `b12977`, the build every number here
  was measured on, whose dylibs load through `@loader_path`. Without a bundled server (a checkout
  run), the proxy takes `llama-server` from `PATH`.
- **The host needs** arm64 macOS and ssh login; Tailscale.app only to reach it from the tailnet,
  since `install.sh` skips the serve route without it. `install.sh uninstall` removes the agents and
  the tailnet route, never the state.
- `CFBundleVersion` names the commit (`-dirty` for uncommitted builds) and the llama.cpp build.
- The checkout's `tools/render_context.py` (stdlib only) renders the context, so a release ships
  from any host with uv and nothing downloaded runs there.

## More

- [Why it is shaped this way: engram on the GPU, two slots, q8 KV, measured](design.md)
- [Relay traps: dead tunnels, stale listeners, expired logins](relay.md)
- [Code: which module owns what, probes, the state directory](code.md)
- [Bench: a client's real requests on candidate models](bench.md)
- [konyok and newer llama.cpp: MTP, prefill, and an SSD cache that could replace ours](konyok.md)
- [The musl sherpa-onnx wheel for the phone: why we build it, and how](sherpa-musl.md)
- [Reading: pictures' text and names in a text, for anketa, on our musl onnxruntime](reading.md)
- [Audio into the model: research for a projector and LoRA, side models first](audio-lora.md)
