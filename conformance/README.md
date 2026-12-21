# Conformance

What the Mac and the phone must serve alike, over HTTP, against a live server with a model loaded or
loadable. Not in `check.sh`: it needs a model. A small one is enough (Qwen2.5-0.5B, Qwen3-0.6B); the
suite loads, unloads and generates a few thousand tokens.

```
conformance/run.sh --model <name> [--base-url URL] [--token T] [--target mac|phone|coderote] [-v -rxXs]
partlab rig local-llm conformance --model <name> ...   # the same, from anywhere
```

Env stands in for flags: `LOCAL_LLM_URL` (default `http://127.0.0.1:11434`), `LOCAL_LLM_TOKEN`,
`LOCAL_LLM_MODEL`, `LOCAL_LLM_TARGET` (default `mac`). Any pytest flag passes through (`-k`, `-x`).

## Targets

| `--target` | Server | `mac_only` | `coderote_gap` |
|---|---|---|---|
| `mac` | local-llm on the Mac | run | run |
| `phone` | local-llm on the phone | skipped | run |
| `coderote` | today's coderote `:local-server` gate | skipped | strict xfail |

- `mac_only`: Anthropic Messages and OpenAI Responses, reshaped for llama-server.
- `coderote_gap`: what the merged server owes both hosts and the gate lacks: the 404 for an unknown
  model, the token, `/admin/*` (status, load, unload), health's model list, resuming a conversation
  after another took the slot. Strict, so a gap closed shows as XPASS, and the mark comes off.
- The `model` name is the registry's on local-llm and the GGUF's stem on the gate (its `--alias`).

## Against the Mac

On the serving Mac, loopback needs no token: `conformance/run.sh --model <name>`. Over the tailnet,
`--base-url https://<machine>.<tailnet>.ts.net --token "$(cat ~/.config/partlab/local-llm/token)"`
from that Mac. Without a token, the test that a remote caller with one is served skips.

The suite loads and unloads `<name>`: a run on the owner's Mac unloads whatever model it replaces,
so run it when no agent works there, or against a second proxy on a spare port with its own
`--state` and `[proxy] port` (never 11434).

## Against the phone

- **From the Mac, over adb**: `adb forward tcp:18080 tcp:<port>`, then `--base-url
  http://127.0.0.1:18080 --target phone` (or `coderote`). The gate's port is new each app start: the
  app's log has it.
- **On the phone**, in a checkout synced by labsync: `uv sync`, then `conformance/run.sh --base-url
  http://127.0.0.1:<port> --target phone`. Needs only httpx and pytest.

Prefill on the phone's CPU runs 40-190 tokens/s, so the prefix tests (three 5k-token prompts on
Qwen2.5's vocabulary) take minutes, not seconds; timeouts are 10 minutes a request.

## How the hard ones measure

- **Saved prefix**: tokens reused, from llama.cpp's `timings.cache_n` (else OpenAI's
  `usage.prompt_tokens_details.cached_tokens`), never wall time. A conversation with another system
  prompt runs between the two that share one, so a server without parking fails: bare llama-server
  with `--cache-ram 0` reused 3 of 5010 tokens.
- **Cancel**: the reply asks for 4000 tokens with `ignore_eos`, hangs up after 8 chunks, and the
  next request must wait less than half the time the rest would have taken at the rate just seen.
- **Auth**: a remote caller is one with `X-Forwarded-For`, as `tailscale serve` sends it.
