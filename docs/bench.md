# Bench: a client's real requests on candidate models

Which model answers a client's own requests soonest and still picks the right tool. Built for
alisa's voice loop, 2026-12-21; its results and choice are in alisa's
[local-model.md](../../alisa/docs/local-model.md).

## Run

```
partlab rig local-llm bench <trajectories> <out dir> <label>=<gguf>=<template kwargs JSON>...
# e.g. qwen3.6=Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf='{"enable_thinking": false}'
python3 probes/bench/bench.py summary <trajectories> <out dir>/*.jsonl --diff
```

- [`models.sh`](../probes/bench/models.sh) starts a standalone llama-server per GGUF on port 11500
  of the serving Mac, beside the proxy's own, from `~/.cache/alisa-bench` there; one slot, 16k
  context. Reads the temperatures after each model with [`tools/temps.py`](../tools/temps.py), which
  needs no sudo, unlike `therm.sh`. Stops its server at the end.
- Trajectories are alisa's: copy them out of the NUC's `station-panel_data` volume into the lab's
  `.cache/alisa/data/`, never into a repo; they hold conversations and memory.
- [`bench.py`](../probes/bench/bench.py) `run` replays one model, `summary` compares runs.

## Method

- **The prefix is parked**, as the proxy does: system prompt and tools are prefilled once and saved
  as a slot file; each request restores it (60-120 ms) and reads only the turn's own tokens. The
  prefix ends where two renders differing in the user's words part, so any chat template works and a
  hybrid model's recurrent state is cut on a token boundary every request shares.
- **The turn's context rides on the last user message**, not on system messages: Qwen's templates
  put the tools after the system text, so context there would split the prefix.
- `--memory-in-prefix` moves alisa's memory into the prefix: it changes only when written.
- `--state` keeps each conversation in the slot, restored only at its start: every request appends
  to the last, the earlier turns whole with their calls and outputs, and of the context only the
  clock and what changed (timers, single lamp lines). The history is gpt's, so the slot parts from
  it at the previous answer, which is prefilled again; a model's own answers would match.
- `--examples FILE` puts alisa's examples, as `python -m alisa.examples` prints them, into the
  prefix as turns after the system one. Trajectories recorded since alisa sends them hold them too:
  a replay without `--state` keeps their words and drops their calls.
- Hosted search becomes a `web_search` function tool. Sampling is Qwen's non-thinking default for
  every model; `chat_template_kwargs` turns thinking off per family (Qwen4 needs `reasoning_effort:
  off` as well, or its template raises on the conflict).
- **First sentence**: first `.!?…` past 12 characters, alisa's shortest spoken part. **Same first
  move**: tool name or talk, against gpt's in the trajectory; gpt is not always right.
- Decode speed per half of a run shows throttling; none in any run so far.
