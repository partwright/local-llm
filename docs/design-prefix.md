# Prefix snapshots: where the cut goes and how it is found

[design.md](design.md) has the rest of the shape.

- **A new conversation starts from a prefix snapshot at an exact boundary.** Clients repeat tools
  and system prompt in every session and part further on: Desktop writes its session folder at token
  ~25k of ~38k, inside the system prompt. Qwen4's recurrent state cannot be cut back, and
  llama-server checkpoints it only near the end of each prompt, so a saved state is reusable only
  where it ends exactly where the new prompt still agrees, token for token (`get_reuse` at b12977
  takes the state as is only then). Qwen4's template renders effort and tools as one system turn,
  then each system message as its own turn. The proxy renders the leading part twice through
  `/apply-template`, the same messages with two different endings, takes the text both share, and
  cuts it after the last newline a `<` follows: a turn's special token, or an XML section of
  Claude's prompt. `/tokenize` checks the cut on 256 chars before and 64 after, and an earlier
  boundary is tried when a token would span it. That text alone goes through `/completion` with
  `n_predict: 0` on a slot and is saved as `prefix-<hash>.bin`. The first conversation with a lead
  of its own does this inline before its turn, which then reads only its tail, so the lead costs one
  save and no extra prefill; when a later conversation parts from a saved one inside the lead, the
  shared part up to the parting is saved in the background the same way. A family of conversations
  so keeps one lead file plus one per parting, never one per conversation. Idea from coderote's
  `PrefixCache` (one prefix per model).
- **The prefix chain is the one index.** Each slot file has a `.prefix` beside it: hashes of the
  leading text (effort and template arguments, tools, system messages, first user message) at every
  1 KiB and at each part's end, so a lead snapshot matches only a request whose lead ends at the
  same char. A request restores the longest saved state whose whole chain it repeats. The Anthropic
  and Responses leads are converted to Chat Completions as llama-server's own converters do at
  b12977 (system blocks joined with the billing stamp masked, `instructions` and developer items as
  system turns, tools reduced to name, description and parameters), since `/apply-template` takes
  only that shape. The character cut it replaced (a dummy user message after a cut system prompt)
  read 12,442 tokens instead of 37,685 on Desktop's request, 25 s instead of 76 s, and still re-read
  ~500 tokens before the cut. The exact cut, measured on the serving Mac with two Chat conversations
  sharing a 67k-character system prompt and 20 tools (2026-12-21,
  `.cache/local-llm/verify/exact_prefix.py`): the first read and saved the 32,802-token lead in 60.7
  s, the second restored it and read 14 tokens, 0.71 s end to end.
- **Two strategies behind the `prefix` seam** ([prefixes.py](../local_llm/prefixes.py)). Both cut
  the same way; they differ in what they keep. `chain` (the Mac) keeps a lead per client and a
  snapshot per parting, over `min_chars`, the snapshot prefilled on a free slot in the background.
  `last-special` (the phone) is coderote's `PrefixCache`: one `lead.bin` per model, replaced by the
  next new conversation with another lead; nothing runs in the background, which on one slot and a
  CPU would hold the slot through minutes of prefill, and the 35B's lead stays one ~226 MB file
  ([local-model-phone-cpu.md](../../../mobile/coderote/docs/local-model-phone-cpu.md)). Two clients
  alternating leads rebuild it each new conversation, at the cost of one save, since the turn goes
  on from the rebuilt lead. A conversation with an earlier reply but no state of its own (evicted,
  or the server restarted) restores a matching lead and never replaces it.
