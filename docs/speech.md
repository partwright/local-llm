# Speech

Recognisers run in the server, so the phone's dictation, alisa and any Mac client share one set of
models, one download path and one replacement list. The microphone, framing and the preview line
stay in the client (coderote).

## Why on the server

- **One registry and download path**: speech models are pinned like GGUFs, every file with its size
  and sha256 in [`platforms/speech/models.toml`](../platforms/speech/models.toml) (coderote's pins,
  generated from its Kotlin catalogues), fetched through the hub into the state's `speech/<model>/`;
  a file takes its name only once its hash matches, so a cut download resumes. Downloads reach only
  that file's `hosts`: Silero comes from GitHub, which the GGUF hub never needs.
- **The loopback costs little** (measured below): 1.2 ms a frame at the median, against 100 ms of
  audio a frame.
- **The cost**: on the phone, the server down means no dictation, a failure mode the in-process
  Kotlin recognisers lack.

## The contract

[`asr/protocols.py`](../local_llm/asr/protocols.py) mirrors coderote's `SpeechToText`:
`Recogniser.start(words) -> Utterance`, `accept(samples) -> str` the whole text so far (which may
rewrite its open tail), `finish()`, `close()`. Samples are `array('f')`, 16 kHz mono, no numpy. A
`Postprocess.apply(text) -> Fixed` returns the text and the spans it replaced; the `[asr]
postprocess` list runs in order, and a later step's replacement moves or drops an earlier step's
spans.

Every stream reply carries the whole text fixed again, so the reply's cost grows with the text and
must stay under a frame (coderote sends 0.1 s). Wordfix indexes its forms by a first word's stems
and sound ends and computes each word's stems once: 1580 chars went from 317 ms to 4 ms on the S26,
same output as the old scan on 3000 random texts of listed forms and noise. Frames that queue behind
a slow reply, such as a tinyasr decode spike (up to 880 ms on its 0.1 s frames), are read together
and answered once, so a spike never leaves a backlog. tinyasr's own `finish` grows with the
utterance (196 ms at 11 s, 637 ms at 135 s): its paragraph pass rereads every committed piece.

- **Named recognisers**: `[asr.recognisers.<name>]`, each a `use` table; `model` names a pinned
  model and becomes its files. A later layer's table with `use` replaces that recogniser, without it
  tunes options; the postprocess list is replaced whole. `Plugins(recognisers=...)` from code wins
  by name; `Plugins(postprocess=...)` replaces the list. A constructor that takes `state` gets the
  state directory; a postprocess's relative `path` lies there.
- **Load on demand, release when idle**: a recogniser loads with its first utterance and frees its
  model `idle_unload_seconds` (30) after its last. coderote freed GigaAM's 240 MB after each
  dictation; a load costs 0.65-0.72 s on the Mac, so a dictation within the window skips it.
- **`sherpa-onnx`**: GigaAM v4 offline with Silero cutting parts at 0.3 s pauses, at most 20 s, each
  recognised while the next is spoken, then near parts once more as one ("Joined parts"). Words
  (config plus a stream's `word` parameters) are spelled in GigaAM's pieces from `tokens.txt` by
  merge rank, each also capitalised; any word switches the decoder from greedy to
  `modified_beam_search` until the next load. Optional dependency: the `asr` extra, imported only at
  load.
- **`pipe`**: tinyasr-pipe's protocol, one process an utterance (`ready`, then u32 count + f32
  frames in, a line of whole text per frame out, count 0 ends), so a GPL model stays out of this
  process. argv: `command`, the model's files in pinned order (the recogniser, Silero, and tinylid
  in a group of several languages), `languages`, `start`, `threads`, and `words` while the client
  gets either word field (below): then the end's line is followed by a JSON array of words. A
  relative `command` lies under the app folder (`bin/tinyasr-pipe`, from `tinyasr-pipe/build.sh`).
- **The helper lives here**, coderote takes its phone build from the release
  ([releases.md](releases.md)): tinyasr at upstream `8bdecc4` is vendored with
  [`tinyasr.patch`](../tinyasr-pipe/tinyasr.patch), which gives each word the log-probability of its
  least sure token; upstream keeps it internal. To move the pin: copy upstream's `src` and `include`
  over `vendor/tinyasr`, apply the patch, rebuild. The phone turns tinyasr's word fields on: the
  release's helper takes the sixth argument; coderote's older one takes five and fails every
  utterance.

- **Favoured words come from the replacement list too** (`favour_list`): a term worth correcting is
  one worth hearing right, so what the list writes is favoured beside the stream's `word`s. The
  shipped list has entries, so GigaAM runs beam search for everyone, about 5x its greedy decode.
- **GigaAM has no language choice**: a client's languages reach tinyasr only, and until the end a
  merge shows GigaAM's text, so English fixed there can still show Cyrillic on the line.

## Joined parts

GigaAM reads each part with no memory of the last. Cut at 0.3 s, a speaker who stops to think gives
it fragments; it ends each with a full stop and, on two or three words of accented English, often
writes them in Cyrillic («Лайк би креатив.»). A longer pause alone would hold the line back, so the
parts stay for the line, and those less than `join` (2 s) apart, 20 s at most together, are
recognised again as one, with 0.25 s of audio kept each side, on a thread beside the stream's. A
stretch's text replaces its parts' when it is ready; `finish` waits for the last.

In the merge, a full stop where GigaAM's audio was cut stays only if another engine that punctuates
stops there too. After the replacement list has run, a dispute whose variants became one spelling is
written once.

Measured on the S26 Ultra, 2026-12-26, one speaker's kept dictations, no reference text, so against
tinyasr, which is no truth either: words that differ from its, words in the other alphabet, and
sentences. 44 clips not looked at while choosing the settings; the words are the replacement lists'
spellings and project names. `giga_heldout.py` and `giga_score.py`, in the lab's
`.cache/coderote/explore/`:

| clips      | recognised             | differ | other alphabet | sentences (tinyasr) |
|------------|------------------------|--------|----------------|---------------------|
| 18 English | parts alone            | 25.6 % | 31             | 86 (37)             |
| 18 English | joined, words favoured | 21.6 % | 19             | 42 (37)             |
| 26 Russian | parts alone            | 14.0 % | 28             | 127 (79)            |
| 26 Russian | joined, words favoured | 11.4 % | 41             | 83 (79)             |

Through this code, merged with tinyasr's kept words, 26 more clips (612 s): disputes 80 to 69, full
stops and other ends 164 to 82, where tinyasr has 81 (`verify/dictation/joined_e2e.py` there). In
Russian the other alphabet is mostly English terms spelled as such, which is the aim. Gain before
the recogniser changed nothing on these recordings (speech 30 dB over the noise).

## Spoken language

tinyasr recognises in one language, as upstream requires since 2026-12-23; before, a re-decode chose
among several at every sentence, and the text flipped. Given several, tinyasr-pipe asks tinylid,
Telegram's 3.9 MB detector, once 1, 2, 5, 10 and 20 s of speech are heard
([`language.rs`](../tinyasr-pipe/src/language.rs)): nothing waits for it. The text starts in the
start language; once tinylid is sure of another, the audio so far is recognised again in it. Leaving
that one takes 80 %, so close languages do not flip. Telegram's thresholds, but its "other" does not
count: accented speech is mostly "other", and there Telegram's rule almost never switched.
Measurements: [research/spoken-language.md](research/spoken-language.md).

## Adapters

A recogniser whose table names an `adapter` runs GigaAM tuned to one speaker, beside the plain one:

```toml
[asr]
github_token_command = ["gh", "auth", "token"]

[asr.recognisers.gigaam-me]
use = "sherpa-onnx"
model = "gigaam-v4"
adapter = "owner/repo/folder"  # @ref for a branch, tag or commit
```

- The folder holds `adapter.toml` (round, scale, the weights' size and sha256, the sha256 of the
  int8 encoder it was trained over) and, in Git LFS, a safetensors file with a `down` and an `up`
  matrix per layer. An adapter for another encoder is refused.
- sherpa-onnx loads no adapter, so a download adds it to the encoder's graph as nodes beside each
  layer ([graft.py](../local_llm/asr/graft.py)): standard library only, since the phone has no onnx
  package. The result is a whole model in `speech/<model>@<recogniser>/`, 240 MB more on disk and no
  slower.
- `POST /admin/recognisers/<name>/download` takes the latest round each time; the next utterance
  runs on it. `GET /admin/recognisers` gives `adapter`: `source`, `round`, `trained`.
- A private repository needs a GitHub token: `{"github_token"}` in that request, used once and never
  stored or logged, so a client that seals its keys keeps them; or what `github_token_command`
  prints. It goes to `api.github.com` and `github.com` only.

[speech-adapt.md](speech-adapt.md) has how an adapter is trained and when it may replace another.

## Engines, merged

GigaAM and tinyasr err in different places, so their disagreement marks the words in doubt; a client
adds engines whose text it already has, such as Yandex's in alisa, so every engine meets in one
merge. `Utterance.words()` gives each word's times and the log-probability of its least sure token
that carries a letter or digit (a punctuation token's doubt is about the comma); a text-only
engine's words have none. Every engine is aligned to the first recogniser by Levenshtein over keys
(lower case, ё as е, no punctuation, a spelled Russian number as its digits: Yandex writes
«пятнадцать» where GigaAM writes 15, and without it every number was a dispute). A word all engines
agree on is written once, as the first spells it; each run where any engine differs becomes
`<first's words|second's|text-only engine's>` in engine order, `∅` for no words. Nothing is decided
here: the reader is a model with the conversation as context, alisa's agent. The text has no
chances: `done` hands each recogniser's words with their times and log-probabilities to the client,
which keeps them.

- **Word fields per recogniser**: `timestamps` (`start`, `end`) and `probabilities` (`logp`), both
  on by default in `[asr.recognisers.<name>]`. Off, the field is absent from each word; both off,
  the engine has no `words`. Only `pipe` saves work: with both off the helper is not asked for its
  words line, and the merge keys on the text's words. sherpa-onnx computes times and log-probs in
  every result whatever is asked, and its greedy or beam choice follows hotwords, not these fields,
  so there they are only dropped. The merge reads the words before the fields go.
- The chances stay out of the text: they are each model's own and not calibrated against each other
  (on the coal clip below, "higher chance wins" picked the reference's word in 14 of 29 disputes),
  and inline alternatives with scores hurt small models without fine-tuning (arXiv 2401.02921).
- Until the end the stream sends the first recogniser's text; both take each frame at once, in two
  threads.

On this M1 Pro, 2026-12-22: 350 s of a phone-recorded Russian interview, GigaAM and tinyasr fed
together in 1 s frames, took 127 s. With tinyasr's file mode on the same clip (the scratch run
before this code), the two agreed on 516 words, of which `gpt-transcribe` wrote 503 the same, and
disagreed in 60 places.

## Routes

- `WS /v1/audio/stream?recogniser=<name>&word=<w>`, `recogniser` repeated to merge: binary frames of
  f32 LE in, each to every recogniser at once; per frame JSON `{"text", "done", "spans"}` after
  postprocess, the first recogniser's text; a text frame `{"engine", "text"}` adds a text-only
  engine; `pause=<s>` is the silence that closes a GigaAM part (0.3 s without), `draft=<s>`
  re-recognises its open part every that many seconds of it and sends that text until the part
  closes (its words feed neither the merge nor `done`; coderote's docs/dictation.md has the phone's
  numbers); a recogniser without parts ignores both; each `skip=<w>` is cut from the start of every
  engine's final text before the merge (a wake word Yandex's text already lacks would open every
  merge with a dispute); with `agree=<n>` a dispute that n engines settle alike (by the same key) is
  their words alone, a tie stays a dispute, and engines that heard nothing there never settle it;
  the text frame `finish` ends with `done: true`, the merged text and `engines`, each engine's
  `{"text"}`, a recogniser's with `"words"`, each `{"text", "start", "end", "logp"}` as its word
  fields allow; an error is `{"error"}` then a close (1008 for the client's fault, 1011 for the
  server's). Tailnet callers need the token in the handshake headers.
- `POST /v1/audio/transcriptions`: OpenAI's multipart (`file`, `model` = recogniser name or two
  joined by `+`, `response_format` json or text). WAV, 16-bit PCM or f32 at any rate and channel
  count: mixed to mono, resampled linearly to 16 kHz in plain Python (no resampler wheel known for
  Android's CPython; speech is band-limited far below either rate), fed in 1 s frames.
- `GET /admin/recognisers`: each one's model, downloaded, loaded, kept, languages, `timestamps`,
  `probabilities`, bytes, download progress, `adapter` ([Adapters](#adapters)); `POST
  /admin/recognisers/<name>/download`; `DELETE /admin/recognisers/<name>` (409 in use); `PUT
  /admin/recognisers/<name>/keep {"keep"}`: loaded now if its model is here, else by its first
  utterance, and never released for idleness; saved in the state's `kept.json` beside the chat
  models' choices, and loaded at start.
- `PUT /admin/recognisers/<name>/languages {"languages"}`: a `pipe` recogniser's codes from its next
  utterance, the first the start one; a single code fixes the language, of several tinylid picks one
  ("Spoken language"). Checked against the codes in the model file's name (`en-ru-uk.tzf.gz`), since
  tinyasr takes every language for an unknown one; saved in `kept.json`, and listed with
  `known_languages` by `GET /admin/recognisers`. The Mac runs `["ru"]`: alisa's commands are Russian
  and mostly too short to pick from.
- `PUT /admin/recognisers/<name>/words {"timestamps", "probabilities"}`: either or both, strict
  booleans, from the next utterance; an absent one stays; saved in `kept.json` over the config's.
- `/admin/replacements`: the wordfix list, `GET` entries, `POST` heard forms onto a spelling, `PUT
  /<canonical>` a line in place, `DELETE /<canonical>?heard=` forms or the line, `POST /reset` back
  to the seed.

## Measured

M1 Pro, 32 GB (not the serving Mac), 2026-12-21, sherpa-onnx 2.0.4, GigaAM v4 int8 at 4 threads,
sherpa's Russian test clip (11.29 s of Pushkin), proxy on a spare port over a temp state;
`.cache/local-llm/verify/asr/stream_latency.py` in the lab sends 113 frames of 0.1 s, each after the
last reply (not at speech pace), three runs, and times the same frames through `Sherpa` in-process.
Two runs agreed within 0.2 ms at the median.

| path                | median  | p95         | max    |
|---------------------|---------|-------------|--------|
| WebSocket, loopback | 1.51 ms | 9.8-10.0 ms | 173 ms |
| in-process `accept` | 0.28 ms | 0.38 ms     | 137 ms |

The max is a frame that closes a part, which decodes it. `finish`: 43-51 ms over the socket, 33-34
ms in-process. Same text both ways; one word split ("Ни чьих" for "Ничьих"), the rest right. A
whole-file transcription: 1.00 s cold (0.72 s of it the load), 0.24 s warm, 47x realtime; a
stereo 44.1 kHz copy gives the same text. On the phone's emulator (design-phone.md), the same clip
and probe, the server in coderote's process tree, 2026-12-22: GigaAM through our musl wheel
([sherpa-musl.md](sherpa-musl.md)) gives the Mac's text, and tinyasr runs through `pipe` (coderote's
`libtinyasr.so`, `command` from the state's config):

| recogniser | WebSocket median | in-process median | added      |
|------------|------------------|-------------------|------------|
| GigaAM     | 2.25 ms          | 0.50 ms           | 1.75 ms    |
| tinyasr    | 28.1-28.2 ms     | 21.9-22.8 ms      | 5.5-6.2 ms |

"In-process" for tinyasr is `Pipe` called directly, itself a helper process. tinyasr's text differs
between runs on the same frames ("лукоморья", "лукоморье"): its own, not the transport's. On the
real S26 not measured yet.
