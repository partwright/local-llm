# Why local-llm is shaped this way

- **Engram on the GPU, so Q4 weights.** Qwen4 carries a per-layer token-embedding table (the
  engram). On the CPU (`--override-tensor per_layer_token_embd=CPU`, the `qwen4-q8` entry) it is
  mmapped from SSD and fits beside Q8 weights, but ran at 10 tok/s a sequence, GPU 0-25% busy, for a
  reason still open ([konyok.md](konyok.md#engram-on-the-cpu)). On the GPU, 48 tok/s. Q8 weights
  plus the engram overflow the Metal working set; Q4 plus the IQ4_NL engram fit at 27 GB resident.
- **Few slots, many clients.** An agent spends much of its wall clock in tools, so a slot per client
  idles; a stateless slot per turn re-prefills the whole context every turn (under Ollama every
  trial timed out on that). The proxy keys a conversation by its system prompt and first user
  message, waits for a free slot, restores the conversation's slot file unless the slot still holds
  it, pins `id_slot`, streams the reply, and saves the state back. 7.5k tokens save in 0.3 s and
  restore in 0.08 s against 13 s of prefill; Qwen4's recurrent layers restore too. Files are
  LRU-evicted past `slot_cache_gb` (40); an evicted conversation pays one cold prefill.
- **A new conversation starts from a prefix snapshot at an exact boundary.** Clients repeat tools
  and system prompt in every session; Qwen4's recurrent state is reusable only where it ends on a
  token boundary the new prompt shares, so the proxy finds that boundary through `/apply-template`
  and saves the lead once. The second conversation on a 32,802-token lead read 14 tokens, 0.71 s:
  [design-prefix.md](design-prefix.md).
- **Two slots, not three.** Decode is one shared GPU budget split across slots:

  | streams | tok/s a stream | context              |
  |---------|----------------|----------------------|
  | 1       | 43-48          | short                |
  | 2       | 33             | short                |
  | 2       | 21.7           | agent turns, 20-128k |
  | 3       | 14.4           | agent turns, 20-96k  |

  Aggregate barely moves, so a third slot only makes every turn slower; with effort `high` single
  turns of 10k+ tokens are common, and two such turns lock two slots. Three clients on two slots
  kept the slot queue at 10-50 s in an agent run.
- **q8 KV at 128k a slot.** KV is 20 KiB a token in f16 (10 of 40 layers attend, the rest is a 60
  MiB recurrent state), so q8 halves it and 2 x 128k fits beside the weights. 96k slots overflowed:
  opencode prompts reach 100k+, and llama-server answers 400 "exceeds the available context size",
  which opencode reports as `ApiRateLimitError`. Even 128k overflowed once (131,645 tokens).
- **Prefill starves decode.** Prefill runs at ~380 tok/s in 2048-token chunks, and while a chunk
  runs the other slot's decode waits; a wave of cold starts after a restart or a slot wipe is slow
  even when every later turn is warm.
- **Effort.** Qwen4's template knows `xhigh`, `high`, `low` and `off`; `medium` is a 400, and
  clients send it by default. Each registry entry carries an `effort` table (`PATCH
  /admin/models/{name}`) the proxy renames the client's effort with, in all three APIs' fields.
- **The proxy reshapes Responses input.** llama-server's `/v1/responses` takes content only as an
  array of parts; opencode sends plain strings, untyped assistant messages and empty reasoning
  items. A request llama-server still rejects is kept in `logs/rejected_<time>_<code>.json`.
- **`/claude` reshapes Claude Code's Messages.** Its ToolSearch answers with `tool_reference` parts,
  which Anthropic's API expands into the tool; llama-server passes them to the chat template, and
  Qwen4's raises a 500 on any part but text and media. Desktop retried one such request 13 times in
  14 minutes. The client already adds the loaded tool to `tools`, so the route sends each part as
  `Tool <name> loaded.`; other `/claude/<path>` calls go to `/<path>`. A separate route keeps
  `/v1/messages` llama-server's own.
- **`/claude` rewrites Claude's system prompt by rules per client version**, so a prefix snapshot
  can form and the model reads its own name and the owner's rules:
  [design-prompt.md](design-prompt.md).
- **A cutoff is typed into the model entry**, `cutoff` with a month range and its basis, since
  nothing at runtime shows it. Qwen publishes none for Qwen4 (checked 2026-12-14): estimates ran
  from 2025-08 (one community probe, unread) to 2026-11 (OpenRouter's unsourced gaps for earlier
  Qwens), and the owner set January 2026 in `knowledge_cutoff` and the entry.

## Seams and platforms

- **One codebase for the Mac and the phone; what differs is chosen, not drifted.** coderote's Kotlin
  server and this one grew two fit checks, two prefix caches and two progress sources for one job.
  Each place the hosts must differ is a seam (`plugins.py`): a `[<seam>]` table names a built-in or
  a `pkg.mod:Attr` with `use`, its other keys are the constructor's options and an unknown one stops
  the start; an instance passed to `create_app(plugins=...)` wins, for a custom implementation
  without a config entry. Built-ins import on first use, so the Mac never imports a phone-only
  dependency.
- **A platform is a config overlay, not a class**: `platforms/<name>.toml` between `config.toml` and
  the state's, chosen by `--platform` or `sys.platform` (a Linux sysroot on the phone counts as
  Android only when `ANDROID_ROOT` is set; otherwise the flag is required). Launchd, `tailscale
  serve` and the APK stay packaging. A later table that names `use` replaces the earlier one whole,
  so options of two implementations never mix; one without `use` tunes options.
- **The catalogue is config, not a seam**: the phone's vetted list differs from the Mac's in data
  only (a file per platform under `platforms/catalogue/`), and Hugging Face is the one source both
  read. A second source (a mirror, another hub) would make it a seam; until then a seam would be an
  interface with one implementation.
- **The budget is a seam because Metal is Mac-only**: the phone got no working set, and 2 slots x
  128k of a 0.6B model came to 18.47 GiB on a 14.7 GiB phone with no warning (fit's own estimate on
  the S26 Ultra, 2026-12-21). Now `metal` on the Mac, `meminfo` at 40 % of `MemTotal` on Android
  (coderote's measured share), `fixed` anywhere; a budget that cannot be read stops the start.
- **The engine is a seam for the command line, not the process**: the supervisor starts whatever
  argv and environment `engine` returns and polls its health path, so an MLX server plugs in as a
  class. `llama-server` keeps the Mac's fixed flags on the phone too (`--cache-ram 0`, since the
  proxy parks slot state on SSD there as well; mmap, which lets the 35B page from flash; flash
  attention, which llama.cpp's CPU build runs); the overlay adds coderote's measured CPU setup: 4
  threads on the top-clocked cores (`cpu_mask = "fastest"` reads sysfs: `0xc3` on the S26),
  `--batch-size 512` so a cancel lands within 512 tokens, and KleidiAI's thread totals.
- **Progress is a seam with one choice on both hosts**: `slots` polls `/slots`, `log` follows the
  server's log as coderote's `ServerLog.kt` did. coderote's docs give no reason to avoid `/slots`
  (its point was that the gate relays bytes unparsed, which polling also keeps), so both overlays
  use `slots`; `log` adds a cancelled flag and needs no HTTP while a batch runs.
- **KV per token follows llama.cpp's cache, layer by layer** (read in its source, anketa's pin
  96ccc3a): no cache for recurrent layers, the MTP head (only the draft context caches it) or Gemma
  4's shared tail; a sliding-window layer holds window + 512 tokens a slot, not the context. Gemma 4
  E2B at 128k and f16 comes to 0.76 GiB where counting every layer as full gave 8.75 (sums over its
  header, read 2026-12-21).
- **Speech is two seams, named and listed**: `[asr.recognisers.<name>]` builds one recogniser each,
  since a host offers several at once (the phone GigaAM and tinyasr), and `[asr] postprocess` is an
  ordered list; the reasons, routes and loopback latency are in [speech.md](speech.md).
- **The phone runs this code too**, on coderote's Alpine Python with locked musl wheels, under
  `platforms/android.toml`: why that Python, why llama-server stays OpenMP-free, how it is tested on
  an emulator: [design-phone.md](design-phone.md).
