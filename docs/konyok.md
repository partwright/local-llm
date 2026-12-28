# konyok and newer llama.cpp: what to take

Read on 2026-12-28: [konyok](https://github.com/oy-ai/konyok) 0.1.0 (`6288ed5`), a Metal LLM engine
in Rust, and llama.cpp at b13735 against our b12977. Source and docs only: nothing here ran on the
serving Mac, and every konyok figure is its authors' own, on an M5 Ultra.

## Decode

One request, Qwen4-35B-A3B UD-Q4_K_XL, tokens per second without prompt time:

| engine          | no MTP | MTP |
|-----------------|--------|-----|
| llama.cpp 1.2.0 | 97     | 125 |
| konyok 0.1.0    | 135    | 180 |

- **Switching engines is not the plan.** The headline 2x is at 64 requests and we run one slot. The
  authors say llama.cpp can be faster on M1 to M4 and have never run Qwen4 there; ours is an M2 Max.
- **MTP is a flag we already ship**: `--spec-type draft-mtp --spec-draft-n-max 1`. The default is 3;
  konyok drafts 1, since the head is trained for the next token only, and about 79 % are kept.
  b12977 saves and restores the draft state with a slot, but slot files made without MTP lack it:
  empty the cache when turning it on.
- **Trimmed draft vocabulary**: konyok's MTP head scores only Cyrillic, part of the Latin tokens and
  the special ones. A miss costs a rejected draft, never a wrong token. llama.cpp has this for
  Qwen3.5 (`d2t`, #29143), not for `qwen4exp`.
- The rest of konyok's lead looks like fused kernels (expert gate, up and the shared expert in one
  dispatch): an inference from its shaders, not a profile, and not something a flag gives us.

## Prefill

- **No clear lead.** Prompt of 512 tokens, konyok against llama.cpp 0.9.0: 4,988 and 4,904 tok/s on
  Qwen3.6-35B-A3B, 6,667 and 7,067 on Qwen3-4B. An 8,192-token prompt on an M4 Pro
  (Qwen3.6-27B): 104.7 and 110.5. For long Qwen4 prompts konyok withdrew its figures until it
  measures again.
- Its fast prefill uses the M5's matrix units, which an M2 Max lacks.
- **Chunk size is worth a try.** konyok reads prompts in chunks of 4,096, llama-server computes 512
  at a time (`--ubatch-size`), and we never set it. 2,048 may read a MoE faster, for more compute
  memory. Unmeasured; our own figure is 32,802 tokens in 60.7 s, 540 tok/s
  ([design-prefix.md](design-prefix.md)).

## llama.cpp's own SSD cache

`--cache-disk PATH` (#32303, b13372, marked experimental) does much of what our slot files do:
states on disk, the longest shared prefix wins, LRU under `--cache-disk-max-size`, kept across a
clean restart, checkpoints and draft state included. It could replace `slots.py`, `prefix.py`,
`prefixes.py` and the restore and save steps of `turns.py`. What we would keep: model loading and
unloading, the API reshaping, prompt rules, status and speed.

What it does not do, read in its source:

- **It spills from RAM.** It needs `--cache-ram`, and a state larger than that limit is skipped, not
  written. Our states reach about 3 GB at 128k.
- **It writes late**: when RAM evicts a state, on shutdown or on sleep. A killed server loses what
  was only in RAM; we save after every turn.
- **It drops a match under 25 % of the saved conversation.** A 32.8k-token lead is not taken from a
  conversation longer than about 131k tokens. We keep the lead as a file of its own.
- **It has no checkpoint inside a system prompt.** Checkpoints sit at user messages and near the
  prompt's end, and Qwen4's recurrent state cannot be cut elsewhere. Conversations that part inside
  the system prompt, as Desktop's did at token 25k of 38k, read it all again; `chain` saves a
  snapshot at that point.
- Other requests wait while it reads or writes a large state.

**Decision: try it, then delete.** Replay the same agent conversations through both and compare the
tokens read again and the time to first token in four cases: a returning conversation, a new one
with a known lead, one that parts inside the system prompt, and the first turn after a kill. Our
code goes if the first two match and the other two are rare enough in the proxy's log.

## Engram on the CPU

[design.md](design.md) blamed the CPU engram's 10 tok/s on a gather in every layer. In b12977
`qwen4exp` has one PLE layer and gathers its rows once, before the first layer; konyok also reads
them on the CPU. b12977 by default leaves a marked table over 4 GiB on the CPU and reads it on
demand (`--lazy-mode auto`); the IQ4_NL engram is 11.5 GB, so `qwen4-q4` probably runs that way too.
The slow `qwen4-q8` run then has another cause, memory pressure for one, and Q8 deserves a new
measurement without `--override-tensor`.
