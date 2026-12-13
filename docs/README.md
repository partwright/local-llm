# local-llm

Qwen4-35B-A3B on a MacBook Pro M2 Max (64 GB) under llama.cpp's `llama-server`, shared by many
agent clients through a slot proxy, optionally reachable from Kubernetes pods through a reverse
tunnel. Built to serve opencode sandboxes as an eval arm; nothing in it is opencode-only except
the Responses-API reshaping in the proxy.

```
tailnet devices ──► tailscale serve :443 ──┐  (token required)
this Mac ─────────────────────────────────┼─► local_llm :11434 ──► llama-server :11435 ──► GPU
pods ──► Service ──► chisel pod ══ tunnel ═┘   (slot queue,        (2 slots x 128k,
                                                state on SSD,       Q4 weights + IQ4_NL
                                                starts/stops        engram, 27 GB)
                                                llama-server)
```

## Run

```
partlab deploy local-llm:work   # build LocalLLM.app here, rsync it to the work Mac, reinstall, health
curl -X POST localhost:11434/admin/models -H 'Content-Type: application/json' -d @model.json
./check.sh                      # ruff, pyright, pytest against a fake llama-server; no model
uv run python probes/restore.py # model loaded: PASS = llama-server reuses a restored slot
RELAY_NS=<namespace> ./relay.sh up   # only for pods: Docker running, kubectl logged in
```

`model.json` names the model, its Hugging Face repo, revision, model file, optional `--shard`
file and llama-server flags; the Qwen4 entries are in `GET /admin/models`. `config.toml` sets
the default model, slots, context, KV type, idle unload (15 min) and the slot cache budget; a
`config.toml` in the state directory overrides it key by key and survives a redeploy. Restart
the agent after editing it (`launchctl kickstart -k gui/$(id -u)/local-llm.proxy`).
Logs: `logs/proxy.log` in the state directory (turns with their timings, loads, refusals), `server.log`
(llama-server). Changing the KV type invalidates the slot files: `DELETE /admin/cache`.

## Endpoints

`GET /` lists every endpoint, whether it needs the token, and the token rule, without a token;
`/openapi.json` and `/docs` describe the same routes, from the same route table. Generation
paths (OpenAI, Responses, Anthropic Messages) run on a slot restored from SSD; the first request
loads the default model (seconds when the files are in the page cache, longer cold); any other
path is forwarded to llama-server as is.

- **Models** live in `models.json`, which only the proxy writes (atomically; a hand edit
  while it runs is lost). Adding one pins the revision to its commit and downloads in the
  background, resuming after a restart; a file counts once its sha256 matches the hub's, since a
  download of the right size was corrupt twice. Deleting one removes the files no other model
  uses; a loaded model must be unloaded first.
- **Storage** reports disk per model, weight files no model claims, and the slot cache, which
  `DELETE /admin/cache` empties (refused while a turn runs, since a turn may be restoring).
- **Speed** comes from llama-server's `timings` (every streamed reply and non-streamed Chat and
  Messages); a non-streamed Responses reply has none, so the proxy times the stream itself
  (first delta, last chunk) and marks the group `measured`. Turns are reduced as they finish
  into token and time sums per model, server parameters (slots, context, KV type, flags),
  source, peak concurrent streams and context bucket: `speed.json` is that dict,
  replaced atomically after each turn. Sums make adding a turn exact and a rate total tokens
  over total time; a mean of per-turn rates would weigh a 10-token reply like a 10k-token one.
  The price: history cannot be regrouped and per-turn spread is gone.

**Access.** The proxy listens on loopback only. `tailscale serve` publishes it to tailnet
devices as `https://<machine>.<tailnet>.ts.net`, never to the internet (that would be funnel)
or the LAN. Requests through serve carry `X-Forwarded-For` and must present the token in
`token` in the state directory as `Authorization: Bearer` or `x-api-key`; local callers, the cluster relay
included, need none. An Anthropic client points `ANTHROPIC_BASE_URL` at the URL with the token
as its key.

## Why it is shaped this way

- **Engram on the GPU, so Q4 weights.** Qwen4 carries a per-layer token-embedding table (the
  engram). On the CPU (`--override-tensor per_layer_token_embd=CPU`, the `qwen4-q8` entry) it is
  mmapped from SSD and fits beside Q8 weights, but every layer's row gather becomes a CPU round
  trip: 10 tok/s a sequence, GPU 0-25% busy. On the GPU, 48 tok/s. Q8 weights plus the engram overflow the Metal working set; Q4 plus the IQ4_NL engram
  fit at 27 GB resident.
- **Few slots, many clients.** An agent spends much of its wall clock in tools, so a slot per
  client idles; a stateless slot per turn re-prefills the whole context every turn (under Ollama
  every trial timed out on that). The proxy keys a conversation by its system prompt and first
  user message, waits for a free slot, restores the conversation's slot file unless the slot
  still holds it, pins `id_slot`, streams the reply, and saves the state back. 7.5k tokens save
  in 0.3 s and restore in 0.08 s against 13 s of prefill; Qwen4's recurrent layers restore too.
  Files are LRU-evicted past `slot_cache_gb` (40); an evicted conversation pays one cold prefill.
- **Two slots, not three.** Decode is one shared GPU budget split across slots:

  | streams | tok/s a stream | context |
  |---|---|---|
  | 1 | 43-48 | short |
  | 2 | 33 | short |
  | 2 | 21.7 | agent turns, 20-128k |
  | 3 | 14.4 | agent turns, 20-96k |

  Aggregate barely moves, so a third slot only makes every turn slower; with effort `high` single
  turns of 10k+ tokens are common, and two such turns lock two slots. Three clients on two slots
  kept the slot queue at 10-50 s in an agent run.
- **q8 KV at 128k a slot.** KV is 20 KiB a token in f16 (10 of 40 layers attend, the rest is a
  60 MiB recurrent state), so q8 halves it and 2 x 128k fits beside the weights. 96k slots
  overflowed: opencode prompts reach 100k+, and llama-server answers 400 "exceeds the available
  context size", which opencode reports as `ApiRateLimitError`. Even 128k overflowed once
  (131,645 tokens).
- **Prefill starves decode.** Prefill runs at ~380 tok/s in 2048-token chunks, and while a chunk
  runs the other slot's decode waits; a wave of cold starts after a restart or a slot wipe is slow
  even when every later turn is warm.
- **Effort.** Qwen4's template knows `xhigh`, `high`, `low` and `off`; `medium` is a 500.
- **The proxy reshapes Responses input.** llama-server's `/v1/responses` takes content only as an
  array of parts; opencode sends plain strings, untyped assistant messages and empty reasoning
  items. A request llama-server still rejects is kept in `logs/rejected_<time>_<code>.json`.

## Relay traps

- **The chisel client can sit "Connected" on a dead tunnel** while pods get ECONNREFUSED; only a
  curl from a pod (`relay.sh check`) proves the path. opencode does not retry ECONNREFUSED, so
  every client mid-turn dies with the tunnel.
- **Restart both ends.** A killed client leaves its reverse listener in the old pod ("Server
  cannot listen on R:11434"); delete the pod, then `up` again.
- **An expired kubectl login looks like a dead relay**: the probe pod never starts. GKE tokens ran
  out about 16 h after `gcloud auth login`.
- The pod URL is the `.svc.cluster.local` name; a server's DNS-rebinding guard refuses the bare
  Service name.

## Code

One responsibility a module in `local_llm/`; `app.py` only wires them into routes.

| module | owns |
|---|---|
| `supervisor.py` | the llama-server process: load on demand, idle unload, never under a request |
| `launch.py` | its command line for a model, and the parameters speed is keyed by |
| `turns.py` | one generation on a slot: restore, stream, save, report timing |
| `slots.py` | the slot queue with affinity, and the state files on SSD |
| `upstream.py` | HTTP to llama-server |
| `conversation.py` | which conversation a request continues; Responses reshaping |
| `registry.py`, `hub.py`, `downloads.py` | the model list, Hugging Face, background downloads |
| `storage.py` | disk use and removal |
| `meter.py`, `speed.py` | timings of one reply; the log and its summaries |
| `auth.py`, `config.py` | the token rule; `config.toml` |

- Async throughout (FastAPI on uvicorn, httpx): FastAPI because the route table also yields the
  OpenAPI schema and the public index, and the MCP SDK mounts into the same Starlette app.
- `probes/` need the model: slot restore, an opencode-shaped Responses call, an agent-shaped load
  test. `tools/therm.sh` prints thermal pressure, GPU residency and power every 10 s (sudo).
- **State**, `~/.config/partlab/local-llm/` (the lab's per-project path; `--state` moves it):
  `models/`, `models.json`, `slots/`, `speed.json`, `logs/`, `token`, the optional
  `config.toml`. The app holds no state, so a deploy replaces it whole.

## Deploy

`ship.sh` builds with `dist.sh` and rsyncs over ssh to the `work-mac` alias (user and key in
`~/.ssh/config`); the app's own `install.sh` signs it ad hoc, writes the LaunchAgents, restarts
the proxy and waits for `/health`. A host gets an app, never a checkout: nothing to `uv sync`, no
Homebrew llama.cpp to upgrade under the measurements.

- **Inside LocalLLM.app** (~97 MB): uv's standalone CPython 3.13 without tkinter, idle and tests;
  the locked runtime packages under `Resources/app/site`; the proxy, compiled at build since the
  app must not write into itself; llama.cpp's own macOS release at `b12977`, the build every
  number here was measured on, whose dylibs load through `@loader_path`. Without a bundled
  server (a checkout run), the proxy takes `llama-server` from `PATH`.
- **The host needs** arm64 macOS, Tailscale.app and ssh login. `install.sh uninstall` removes the
  agents and the tailnet route, never the state.
- `CFBundleVersion` names the commit (`-dirty` for uncommitted builds) and the llama.cpp build.
