# Why local-llm is shaped this way

- **Engram on the GPU, so Q4 weights.** Qwen4 carries a per-layer token-embedding table (the
  engram). On the CPU (`--override-tensor per_layer_token_embd=CPU`, the `qwen4-q8` entry) it is
  mmapped from SSD and fits beside Q8 weights, but every layer's row gather becomes a CPU round
  trip: 10 tok/s a sequence, GPU 0-25% busy. On the GPU, 48 tok/s. Q8 weights plus the engram
  overflow the Metal working set; Q4 plus the IQ4_NL engram fit at 27 GB resident.
- **Few slots, many clients.** An agent spends much of its wall clock in tools, so a slot per
  client idles; a stateless slot per turn re-prefills the whole context every turn (under Ollama
  every trial timed out on that). The proxy keys a conversation by its system prompt and first
  user message, waits for a free slot, restores the conversation's slot file unless the slot
  still holds it, pins `id_slot`, streams the reply, and saves the state back. 7.5k tokens save
  in 0.3 s and restore in 0.08 s against 13 s of prefill; Qwen4's recurrent layers restore too.
  Files are LRU-evicted past `slot_cache_gb` (40); an evicted conversation pays one cold prefill.
- **A new conversation starts from a prefix snapshot at an exact boundary.** Clients repeat tools
  and system prompt in every session and part further on: Desktop writes its session folder at
  token ~25k of ~38k, inside the system prompt. Qwen4's recurrent state cannot be cut back, and
  llama-server checkpoints it only near the end of each prompt, so a saved state is reusable only
  where it ends exactly where the new prompt still agrees, token for token (`get_reuse` at b12977
  takes the state as is only then). Qwen4's template renders effort and tools as one system turn,
  then each system message as its own turn. The proxy renders the leading part twice through
  `/apply-template`, the same messages with two different endings, takes the text both share, and
  cuts it after the last newline a `<` follows: a turn's special token, or an XML section of
  Claude's prompt. `/tokenize` checks the cut on 256 chars before and 64 after, and an earlier
  boundary is tried when a token would span it. That text alone goes through `/completion` with
  `n_predict: 0` on a slot and is saved as `prefix-<hash>.bin`. The first conversation with a lead
  of its own does this inline before its turn, which then reads only its tail, so the lead costs
  one save and no extra prefill; when a later conversation parts from a saved one inside the lead,
  the shared part up to the parting is saved in the background the same way. A family of
  conversations so keeps one lead file plus one per parting, never one per conversation. Idea from
  coderote's `PrefixCache` (one prefix per model).
- **The prefix chain is the one index.** Each slot file has a `.prefix` beside it: hashes of the
  leading text (effort and template arguments, tools, system messages, first user message) at every
  1 KiB and at each part's end, so a lead snapshot matches only a request whose lead ends at the
  same char. A request restores the longest saved state whose whole chain it repeats. The Anthropic
  and Responses leads are converted to Chat Completions as llama-server's own converters do at
  b12977 (system blocks joined with the billing stamp masked, `instructions` and developer items as
  system turns, tools reduced to name, description and parameters), since `/apply-template` takes
  only that shape. The character cut it replaced (a dummy user message after a cut system prompt)
  read 12,442 tokens instead of 37,685 on Desktop's request, 25 s instead of 76 s, and still
  re-read ~500 tokens before the cut. The exact cut, measured on the serving Mac with two Chat
  conversations sharing a 67k-character system prompt and 20 tools (2026-12-21,
  `.cache/local-llm/verify/exact_prefix.py`): the first read and saved the 32,802-token lead in
  60.7 s, the second restored it and read 14 tokens, 0.71 s end to end.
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
- **`/claude` rewrites Claude's system prompt by rules per client version**, so a prefix
  snapshot can form and the model reads its own name and the owner's rules:
  [design-prompt.md](design-prompt.md).
- **A cutoff is typed into the model entry**, `cutoff` with a month range and its basis, since
  nothing at runtime shows it. Qwen publishes none for Qwen4 (checked 2026-12-14): estimates ran
  from 2025-08 (one community probe, unread) to 2026-11 (OpenRouter's unsourced gaps for earlier
  Qwens), and the owner set January 2026 in `knowledge_cutoff` and the entry.
