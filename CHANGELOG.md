# local-llm

## Current state — 2026-12-23

Qwen4-35B-A3B under llama-server on the second MacBook, behind a slot proxy, serving agent clients
on the Mac, the tailnet and, through a reverse tunnel, Kubernetes pods.

- One endpoint for OpenAI Chat, Responses and Anthropic Messages; the model loads on the first
  request and unloads after 15 idle minutes.
- The OpenAI-shaped paths answer a `model` the registry does not know with a 404 carrying the known
  names, before any weights load; Anthropic clients keep their own names. `GET /v1/models` lists the
  registry in the OpenAI shape and never loads llama-server.
- Two slots shared by many clients: a conversation's slot state is saved to SSD and restored, so a
  returning agent skips the prefill; a new one starts from a saved lead or shared prefix cut at an
  exact template boundary, saved on the first conversation.
- `GET /admin/status` shows each slot live (restoring, prefilling with percent and rate, decoding
  with rate, saving) and the queue for a slot.
- Adding a model warns when weights, KV cache and a margin pass the host's memory budget: Metal's
  working set on the Mac, 40 % of `MemTotal` on Android, or a fixed size; an unreadable budget stops
  the start.
- Seams switch implementation by a config `use` table or an instance from code; a platform overlay
  (`--platform mac|android`) sits between `config.toml` and the state's override.
- The `engine` seam starts each model's server: llama-server with threads, core pinning (a hex mask
  or the fastest cores from sysfs), `--batch-size`, extra flags and environment from config; the
  Android overlay carries coderote's phone setup. The `progress` seam reads slot work from `/slots`
  or the server's log, which also shows a cancelled request.
- The `prefix` seam picks how a new conversation starts: `chain` (the Mac: leads and snapshots where
  conversations part, `min_chars` moved from `[server]` to `[prefix]`) or `last-special` (Android:
  coderote's one saved lead per model, nothing in the background).
- The fit counts KV as llama.cpp allocates it: Gemma's sliding-window layers hold a window, its
  shared layers none, and the header read stops at the architecture's keys (4 MB, not 16).
- Models, storage and speed through the admin API: pinned Hugging Face revisions, sha256-checked
  downloads, per-group token and time sums.
- A catalogue per platform: vetted models pinned in `platforms/catalogue/<name>.toml` (the phone's
  seven from coderote), installed by name; Hugging Face's GGUF search and a pick of one hit's 4-bit
  file; split GGUFs download whole from their first part; downloads reach only the allowed hosts.
- Images: each Qwen4 entry loads its vision projector (`--mmproj`), and each model reports its
  capabilities as llama-server runs it.
- `/claude` rewrites Claude's system prompt by rules per client version (Desktop's 23% shorter,
  Qwen4's own identity and cutoff, the owner's personalization and context, filled in at build, in
  place of the sections they contradict, its own name in place of Claude's, no instructions for the
  tools claude-local disables) by section and by regex edit, and reports drift in the reply and `GET
  /admin/prompt`.
- Each model entry can carry its training cutoff, a month range with its basis.
- Ships as one self-contained LocalLLM.app (Python, packages, llama.cpp b12977) with `partlab deploy
  local-llm:work`; state stays in `~/.config/partlab/local-llm/`.
- Starts at login; tailnet callers need the token.
- An HTTP conformance suite (`partlab rig local-llm conformance`) runs against a live server, Mac or
  phone, and marks what today's coderote gate lacks as expected failures.
- The `wordfix` postprocess, ported from coderote with identical output on 4000 generated lines: the
  replacement list's mishearings, case endings and sound-alikes become the owner's spelling; the
  list is the owner's copy in the state, the seed until then, edited one line at a time.
- Speech in the server: named recognisers (`sherpa-onnx` GigaAM with Silero parts and hotwords,
  `pipe` for tinyasr-pipe) loaded on demand and freed after 30 idle seconds, a WebSocket stream
  of 0.1 s frames (1.5 ms a frame on loopback against 0.28 ms in-process), OpenAI's
  `/v1/audio/transcriptions` for WAV at any rate, speech models pinned and downloaded like GGUFs,
  and the replacement list edited over `/admin/replacements`.
- `PUT /admin/models/<name>/keep` and `PUT /admin/recognisers/<name>/keep` hold any model loaded, or
  let it go when idle, at runtime; the choice outlives a restart (`kept.json` in the state).
- GigaAM's near parts are recognised again as one for the final text, its cut-made full stops
  dropped where the other engine does not stop, the replacement list's spellings favoured (`join`,
  `favour_list`); a dispute the list settles is written once.
- Engines merged on one stream (`recogniser` repeated, model `a+b` on the file route): every
  recogniser takes each frame at once, a client adds text-only engines (alisa: Yandex's), and the
  end's text keeps agreed words and writes each disagreement as every engine's variant,
  `<свет|цвет|свет>`, for alisa's agent to settle; `done` carries each engine's text and each
  recogniser's words with their log-probabilities. A spelled number agrees with its digits. GigaAM
  and tinyasr give their words with the doubt of their least sure letter token.
- A stream's `pause` sets the silence that closes GigaAM's part, and `draft` recognises the open
  part again every that many seconds of it, its text shown until the part closes: on the phone, a
  word on the line 0.2 s after it ends instead of 2.7 s.
- `PUT /admin/recognisers/<name>/languages` sets a `pipe` recogniser's tinyasr codes from its next
  utterance, checked against the model file's name and saved in `kept.json`; the Mac's tinyasr runs
  Russian only, since `["ru", "en"]` turned «Алиса, выключи свет» English.
- `timestamps` and `probabilities` per recogniser, in its table and over `PUT
  /admin/recognisers/<name>/words`, saved in `kept.json`: off, the field leaves each word in `done`;
  both off, the words go. They replace `pipe`'s `words = false`: with both off tinyasr-pipe is not
  asked for its words line, and the merge keys on the text, which before got no words at all.
- `tinyasr-pipe` moved here from coderote with tinyasr vendored and patched for word doubt; built
  for the Mac into the bundle and, with `--phone`, for the phone's release. The Mac runs tinyasr.
- A stream reply stays flat with length: wordfix finds candidates by a first-word index (1411 chars:
  274 ms a reply before, 5 ms after), and frames that queued behind a slow reply get one answer.
- sherpa-onnx's Python wheel for CPython 3.14 on musl aarch64, absent upstream, for GigaAM on the
  phone: built in Docker from pinned sources with a static onnxruntime 1.28.2
  (`wheels/sherpa-onnx-musl/`, `partlab rig local-llm sherpa-wheel`).
- The phone's release: llama-server (moved from coderote into `natives/llama/`) and tinyasr-pipe as
  static musl executables, the musl site with our sherpa-onnx wheel (it and llama-server cached by
  their pins), the source and `SHA256SUMS` (`release.sh`, `docs/releases.md`). `--server PATH` names
  the llama-server to run.
- v0.1.2 is the first release with the Mac's LocalLLM.app beside the phone's assets.
- The Mac's llama.cpp tarball is pinned by sha256 in `dist.sh`; `tools/llama-mac-bump.sh <build>`
  moves the build and its hash together.
- v0.1.1 builds the wheel's re2, which v0.1.0 left undefined so sherpa-onnx failed at import on the
  phone; the wheel build now imports it before it ships.
- v0.1.3 stubs the two TTS names upstream left out with TTS off, which stopped v0.1.1's build at the
  import check.
- v0.1.4 ships the flat stream replies to the phone.
- v0.1.5 is the first tag to restore CI's caches: they now live on master, which builds when a
  cached input moves; every earlier tag rebuilt everything under its own ref.
- v0.1.6 serves OCR (`POST /v1/ocr`) and NER (`POST /v1/ner`) for anketa on our own musl
  onnxruntime 1.28.2 wheel, shipped in the additive `site-reading` asset; built on the Mac and
  published with `publish.sh`.
- v0.1.7 paces GigaAM per stream (`pause`, `draft`) for coderote's live line, and is the first
  release CI publishes again from its tag, `publish.sh` now only checking and pushing it.
- v0.1.8 runs GigaAM with a speaker's adapter from a GitHub repository, and recognises its near
  parts again as one for the final text, without the full stops cut parts got. Asset names are
  unchanged.
- Of several languages tinyasr now speaks one at a time: tinylid, Telegram's detector, picks it from
  the first seconds and holds it, where each sentence used to choose again and flip. Models of
  several languages gain `tinylid.bin.gz` (3.9 MB): download them again. tinyasr is at `8bdecc4`.
- v0.1.9 has tinyasr pick its language once, with tinylid, for coderote's live line: download the
  tinyasr model again for its new file. Asset names are unchanged.
- The release also carries the Mac's LocalLLM.app (`LocalLLM-macos-arm64.tar.gz`, by
  `dist.sh --public`), and one `SHA256SUMS` over all five assets. `ship.sh` deploys that release,
  checked by hash, with the owner's context rendered in by the new `context.sh`; `ship.sh --local`
  builds here as before.
- Reading for anketa: `POST /v1/ocr` (PP-OCRv5 mobile detector and East Slavic reader) and `POST
  /v1/ner` (rubert-base-pii-ner, windows of 510 tokens), ported step for step from anketa's Kotlin:
  D28's twelve invented screenshots read 0.27% CER, 80/80 numbers, the app's text on every one, on
  the Mac and on musl. Models pinned and downloaded like the speech models (`/admin/readers`),
  loaded on demand, freed after 30 idle seconds (`docs/reading.md`).
- A recogniser's `adapter` names a speaker's LoRA in a GitHub repository, private or not: its
  download grafts the latest round into a copy of GigaAM's int8 encoder with the standard library
  alone, so the phone can do it too (`docs/speech.md`, "Adapters").
- onnxruntime 1.28.2's Python wheel for CPython 3.14 on musl aarch64, absent from PyPI, built from
  the sherpa wheel's pins (`wheels/onnxruntime-musl/`), shipped with the rest of the `reading` extra
  (numpy moved into it) as `site-reading-cp314-musllinux-aarch64.tar.gz`, 45.5 MB, so the base site
  coderote ships stays 19.8 MB; without it the reading routes answer 503.
- Releases are published by CI from a `v<version>` tag, and only from it: `publish.sh <version>`
  checks the tree, the version and the CHANGELOG's `- v<version>` entry and pushes the tag with
  master; `release.yml` builds every asset, writes one `SHA256SUMS` and creates the release with
  that entry as notes. Master builds nothing; each tag builds cold, about 40 minutes. Each cache
  carries a hash of its inputs and rebuilds when it does not match.
- Not yet: the relay needs a live kubectl login; coderote's download of a CI-published release; the
  static wheel checked on the emulator (the build against Alpine's shared onnxruntime passed there).
