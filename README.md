# local-llm

Qwen4-35B-A3B on a MacBook Pro M2 Max (64 GB) under llama.cpp's `llama-server`, shared by many
agent clients through a slot proxy, optionally reachable from Kubernetes pods through a reverse
tunnel. Built to serve opencode sandboxes as an eval arm; nothing in it is opencode-only except
the Responses-API reshaping in the proxy.

```
tailnet devices ──► tailscale serve :443 ──┐  (token required)
this Mac ─────────────────────────────────┼─► proxy.py :11434 ──► llama-server :11435 ──► GPU
pods ──► Service ──► chisel pod ══ tunnel ═┘   (slot queue,        (2 slots x 128k,
                                                state on SSD,       Q4 weights + IQ4_NL
                                                starts/stops        engram, 27 GB)
                                                llama-server)
```

## Run

```
brew install llama.cpp          # measured on build 12977
python3 download.py             # Q4 shard 1 + IQ4_NL engram into .cache/models, sha256-checked
./install.sh                    # proxy under launchd, Tailscale at login, tailscale serve
python3 -m unittest tests/test_proxy.py   # proxy logic, no model needed
python3 tests/test_restore.py   # model loaded: PASS = llama-server reuses a restored slot
RELAY_NS=<namespace> ./relay.sh up   # only for pods: Docker running, kubectl logged in
```

`config.toml` sets the quant, slots, idle unload (15 min) and serve.sh's environment; restart
the agent after editing it (`launchctl kickstart -k gui/$(id -u)/local-llm.proxy`). Logs:
`.cache/logs/proxy.log` (requests, loads, refusals), `server.log` (llama-server). Changing the
weights or the KV type invalidates the slot files: unload, then empty `.cache/slots`.

## Endpoints

Every OpenAI, Responses and Anthropic Messages path of llama-server goes through, with slot
restore on the generation ones; the first request loads the weights (a few seconds when the
files are in the page cache, longer cold).

- `GET /health`: answered by the proxy, never loads the model.
- `GET /admin/status`: loaded, quant, pid, requests in flight, seconds until unload.
- `GET /admin/models`: every weight file under `.cache/models` with its size and whether the
  running server maps it.
- `POST /admin/load {"quant": "q4"}`, `POST /admin/unload`: 409 while a request is in flight.

**Access.** The proxy listens on loopback only. `tailscale serve` publishes it to tailnet
devices as `https://<machine>.<tailnet>.ts.net`, never to the internet (that would be funnel)
or the LAN. Requests through serve carry `X-Forwarded-For` and must present the token in
`.cache/token` as `Authorization: Bearer` or `x-api-key`; local callers, the cluster relay
included, need none. An Anthropic client points `ANTHROPIC_BASE_URL` at the URL with the token
as its key.

## Why it is shaped this way

- **Engram on the GPU, so Q4 weights.** Qwen4 carries a per-layer token-embedding table (the
  engram). On the CPU (`ENGRAM=cpu`) it is mmapped from SSD and fits beside Q8 weights, but every
  layer's row gather becomes a CPU round trip: 10 tok/s a sequence, GPU 0-25% busy. On the GPU,
  48 tok/s. Q8 weights plus the engram overflow the Metal working set; Q4 plus the IQ4_NL engram
  fit at 27 GB resident.
- **Few slots, many clients.** An agent spends much of its wall clock in tools, so a slot per
  client idles; a stateless slot per turn re-prefills the whole context every turn (under Ollama
  every trial timed out on that). `proxy.py` keys a conversation by its system prompt and first
  user message, waits for a free slot, restores the conversation's slot file unless the slot
  still holds it, pins `id_slot`, streams the reply, and saves the state back. 7.5k tokens save
  in 0.3 s and restore in 0.08 s against 13 s of prefill; Qwen4's recurrent layers restore too.
  Files are LRU-evicted past `--cap-gb` (40); an evicted conversation pays one cold prefill.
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
  items. A request llama-server still rejects is kept as `.cache/logs/rejected_<time>_<status>.json`.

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

## Files

- `.cache/` (ignored): `models/` weights, `slots/` slot files, `logs/` logs and rejected
  requests, `token`, `load/` load-test output.
- `tests/load.py` drives N agent-shaped streams through the proxy and reports per-stream decode.
- `tools/therm.sh` prints thermal pressure, GPU residency and power every 10 s (sudo).
