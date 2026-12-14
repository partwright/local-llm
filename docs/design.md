# Why local-llm is shaped this way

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
- **A new conversation starts from a prefix snapshot.** Clients repeat tools and system prompt
  in every session and part further on: Desktop writes its session folder at token ~25k of ~38k,
  after the tools, which Qwen's template renders first. Qwen4's recurrent state cannot be cut
  back, and llama-server checkpoints it only near the end of each prompt, so a sibling
  conversation's state is no use: its checkpoints lie past the parting. Each slot file has a
  `.prefix` beside it, chained hashes of 1 KiB chunks of tools, system and first message. When a
  new conversation parts from a saved one, the proxy sends, in the background, the same request
  cut at the parting chunk and saves that state as `prefix-<hash>.bin`; later conversations
  restore it and read ~500 tokens before the cut plus their own tail. Measured on Desktop's
  request: 12,442 tokens read instead of 37,685, 25 s instead of 76 s. The same match restores a
  conversation whose key changed but whose prefix did not.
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
- **Effort.** Qwen4's template knows `xhigh`, `high`, `low` and `off`; `medium` is a 400, and
  clients send it by default. Each registry entry carries an `effort` table (`PATCH
  /admin/models/{name}`) the proxy renames the client's effort with, in all three APIs' fields.
- **The proxy reshapes Responses input.** llama-server's `/v1/responses` takes content only as an
  array of parts; opencode sends plain strings, untyped assistant messages and empty reasoning
  items. A request llama-server still rejects is kept in `logs/rejected_<time>_<code>.json`.
- **`/claude` reshapes Claude Code's Messages.** Its ToolSearch answers with `tool_reference`
  parts, which Anthropic's API expands into the tool; llama-server passes them to the chat
  template, and Qwen4's raises a 500 on any part but text and media. Desktop retried one such
  request 13 times in 14 minutes. The client already adds the loaded tool to `tools`, so the
  route sends each part as `Tool <name> loaded.`; other `/claude/<path>` calls go to `/<path>`. A
  separate route keeps `/v1/messages` llama-server's own.
- **`/claude` rewrites Claude's system prompt by rules.** Its first block is a billing header
  whose version carries a per-conversation fingerprint (`2.1.345.3db`, `.825` in two captures),
  so every conversation parted from every other right after the tools and no prefix snapshot
  was ever made; the route drops it. The rest is cut into sections keyed by XML tag path (per
  system block: `<computer_use>` opens in one and closes in the next) or `#`/`##` heading, and
  `local_llm/prompt_rules/<entrypoint>/<version>.toml` replaces some: `product_information` and
  `knowledge_cutoff` say Qwen4 in Claude's harness, policy sections go, and the owner's
  personalization (`tools/AGENTS/anthropic/5-gen/prompt.template.md`, which Desktop never sends
  here) takes the place of the Desktop sections it contradicts or of dropped ones: tone, asking,
  verification, evidence, calculation, Markdown as the only document format, and the web tools
  (webshot's shot first: a page as an image costs far fewer tokens than its DOM text), and the
  owner's `{{user_context?}}`, which `dist.sh` fills from the lab's private config through
  `tools/render_context.py`, so the serving Mac never holds the context file. Then `[rename]` swaps the word Claude for Qwen
  everywhere but in product names ("Claude Code", "Claude desktop"), so a 3B-active model reads
  its own name instead of mapping one to the other on every rule. Local paths in recorded texts
  are masked to `<session>/...`, so a rules file names no machine and a new session drifts
  nothing; a test fails one that does. Desktop's system prompt is 20% shorter. A version seen
  first gets a copy of the latest one's rules in the state
  directory. Each request is checked against the version's recorded sections: new and missing
  keys, and a replaced section whose word-set Jaccard distance from the recorded text passes
  `drift_max_distance`, still replaced. On a conversation's first turn the report is appended to
  the reply as one more text block, and cut from the history the client sends back, since the
  model never wrote it and the saved slot state lacks it; `logs/prompt_drift/` keeps it with the
  request, and `tools/prompt_rules.py` refreshes a rules file from that request.
- **Rules change in the explainers' loop.** Draft every replacement whole in the rules file; the
  owner reviews the TOML and answers in a batch, a tone remark applies to every replacement, and
  the file settles before the docs do.
- **A cutoff is typed into the model entry**, `cutoff` with a month range and its basis, since
  nothing at runtime shows it. Qwen publishes none for Qwen4 (checked 2026-12-14): estimates ran
  from 2025-08 (one community probe, unread) to 2026-11 (OpenRouter's unsourced gaps for earlier
  Qwens), and the owner set January 2026 in `knowledge_cutoff` and the entry.
