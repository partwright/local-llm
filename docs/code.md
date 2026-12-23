# Code

One responsibility a module in `local_llm/`; `app.py` only wires them into routes.

| module                                    | owns                                                                              |
|-------------------------------------------|-----------------------------------------------------------------------------------|
| `backends.py`                             | a server per model, by the name a request gives; models kept loaded               |
| `kept.py`                                 | which models stay loaded, set through the API, kept across restarts               |
| `supervisor.py`                           | the llama-server process: load on demand, idle unload, never under a request      |
| `launch.py`                               | where a model's server keeps slot files and its log; what speed is keyed by       |
| `engine.py`                               | the `engine` seam: llama-server's argv and env, threads and core pinning          |
| `turns.py`                                | one generation on a slot: restore or open by the seam, stream, save, timing       |
| `slots.py`                                | the slot queue with affinity, and the state files on SSD                          |
| `live.py`                                 | what each slot does right now, for `/admin/status`                                |
| `progress.py`                             | the `progress` seam: a slot's work from `/slots` or from the server's log         |
| `upstream.py`                             | HTTP to llama-server                                                              |
| `conversation.py`                         | which conversation a request continues; Responses reshaping                       |
| `prefix.py`                               | a request's lead as llama-server renders it, its chain, its exact rendered prefix |
| `prefixes.py`                             | the `prefix` seam: `chain` snapshots, or `last-special`'s one lead per model      |
| `prompt.py`                               | Claude's system prompt by rules per client version, drift and its report          |
| `registry.py`, `hub.py`, `downloads.py`   | the model list, Hugging Face, background downloads                                |
| `catalogue.py`                            | the platform's vetted models, search and pick beyond them, split GGUF parts       |
| `gguf.py`, `fit.py`                       | a GGUF header; KV per layer kind (full, window, shared, recurrent); fit to budget |
| `plugins.py`                              | seams: a config `use` table or a code instance picks each one's implementation    |
| `budget.py`                               | the `budget` seam: Metal's working set, a share of `MemTotal`, or a fixed size    |
| `asr/wordfix.py`, `asr/listed.py`         | the `wordfix` postprocess: the replacement list, its matching, line-by-line edits |
| `asr/speech.py`                           | named recognisers: load on demand, idle release; the postprocess chain            |
| `asr/sherpa.py`, `asr/pieces.py`          | GigaAM through sherpa-onnx with Silero parts; words spelled as hotword pieces     |
| `asr/pipe.py`                             | a recogniser in a helper process on tinyasr-pipe's protocol                       |
| `asr/merge.py`                            | engines on one utterance: agreed words, disputes as every engine's variant        |
| `asr/numbers.py`                          | Russian number words as digits, for the merge's keys                              |
| `tinyasr-pipe/`                           | the helper: Rust, tinyasr vendored with `tinyasr.patch`; `build.sh [--phone OUT]` |
| `asr/models.py`                           | pinned speech models, their downloads into the state's `speech/`                  |
| `asr/audio.py`, `asr/routes.py`           | frames and WAV files to 16 kHz mono; the stream, transcription and admin routes   |
| `reading/ocr.py`                          | a picture to its lines: PP-OCRv5 detector, reader and layout, anketa's steps      |
| `reading/ner.py`                          | a text to its entities: WordPiece, windows, B-/I- labels joined into spans        |
| `reading/readers.py`, `reading/routes.py` | both readers on onnxruntime, load on demand, idle release; their routes           |
| `storage.py`                              | disk use and removal                                                              |
| `meter.py`, `speed.py`                    | timings of one reply; the log and its summaries                                   |
| `auth.py`, `config.py`                    | the token rule; `config.toml` under its platform overlay and the state's override |

- Async throughout (FastAPI on uvicorn, httpx): FastAPI because the route table also yields the
  OpenAPI schema and the public index, and the MCP SDK mounts into the same Starlette app.
- `probes/` need the model: slot restore, an opencode-shaped Responses call, an agent-shaped load
  test, and the [bench](bench.md) of a client's real requests on candidate models.
  [`conformance/`](../conformance/README.md) is the HTTP suite the Mac and the phone must both pass,
  run against a live server, outside `check.sh`. `tools/prompt_rules.py` refreshes a prompt rules
  file from a request. `tools/therm.sh` prints thermal pressure, GPU residency and power every 10 s
  (sudo); `tools/temps.py` the temperatures once, without sudo.
- **State**, `~/.config/partlab/local-llm/` (the lab's per-project path; `--state` moves it):
  `models/`, `models.json`, `slots/<model>/`, `speed.json`, `logs/`, `token`, the optional
  `config.toml`. The app holds no state, so a deploy replaces it whole.
