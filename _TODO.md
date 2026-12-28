# _TODO

26.12.22 · impact: high · effort: 1h
- 🎯 Qwen4's own MTP head as the draft: `--spec-type draft-mtp --spec-draft-n-max 1`, no second
  model; measure acceptance and decode on the Mac, then the S26 ([why 1](docs/konyok.md#decode),
  [llama.cpp docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md))

26.12.22 · impact: high · effort: 4h
- 🏁 DFlash2 draft for Qwen4, as [MobiInfer](https://github.com/IPADS-SAI/Mobiinfer-Android) runs
  at 76.7 t/s ([DFlash](https://github.com/z-lab/dflash),
  [GGUF](https://huggingface.co/foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF)); check llama.cpp
  [#33695](https://github.com/ggml-org/llama.cpp/pull/33695) is merged

26.12.14 · impact: med · effort: 1h
- 🖼️ Test Desktop file artifacts without mcp__cowork: does an .html preview render, does
  localStorage survive; fix `<artifacts>` rules

26.12.21 · impact: med · effort: 4h
- ✅ ✂️ Prefix snapshot at an exact template boundary (`/apply-template` twice, coderote's
  PrefixCache), built on the first conversation

26.12.21 · impact: med · effort: 4h
- ✅ 📈 Per-slot live state in `/admin/status` (queued, restoring, prefill %, decode t/s) from
  llama-server's `/slots`

26.12.21 · impact: low · effort: 1h
- ✅ 🧮 Memory-fit warning on model add: weights + GGUF-header KV per token x context, against the
  Metal working set

26.12.21 · impact: med · effort: 4h
- 🏎️ Draft model for Qwen4-35B-A3B decode: AGofficial/Qwen4-9b-Preview (3.3 GB, pruned, untrained)
  via llama-server --model-draft

26.12.21 · impact: high · effort: 1w
- 🧠 LRU GPU cache of the most used engram rows (72 B each, 16 hashed n-gram lookups a token), CPU on
  miss: Q8 weights on GPU

26.12.21 · impact: med · effort: 15m
- 📋 Fill platforms/catalogue/mac.toml from the serving Mac's models.json: Qwen4 and Qwen3.6 pins

26.12.22 · impact: med · effort: 1h
- 📏 Android `[fit] margin_gb` measured on the S26: the Mac's 3 GiB on top of a 40 % share warns the
  2B at 4.3 vs 2.3 GiB

26.12.22 · impact: med · effort: 4h
- 📱 Emulator rig `[rig.emulator]`: bundle, push into coderote by run-as, finds its lib dir, non-i8mm
  llama-server, tests + restore + conformance

26.12.22 · impact: med · effort: 15m
- ⏱️ Time coderote's llama-server build on this Mac in Docker against the phone's 2 min 43 s:
  phone 0.28 s per step, Mac 0.33 s

26.12.23 · impact: low · effort: 1h
- 🔥 A kept pipe recogniser holds a spare helper started ahead, so tinyasr's per-phrase spawn and
  model load leave the phrase's path

26.12.23 · impact: high · effort: 1d
- 🔁 Saved conversations answer matched prefixes without a model call, or draft speculatively: first
  check llama.cpp's n-gram lookup cache in b12977's llama-server

26.12.23 · impact: med · effort: 1h
- 🔐 Speech files pass `asr/models.py` `_whole()` on size alone; check sha256 like `hub.py` does

26.12.23 · impact: high · effort: 1d
- 🎯 wordfix replaces unconditionally: gate each replacement on the recogniser's word probability and
  the words around it; owner's dictation 05:00

26.12.23 · impact: high · effort: 4h
- ⏱️ Speech latency log per utterance: load, first word, final, queue and memory, in the state's
  `logs/`; the phone's slow 04:5x dictation left no trace

26.12.23 · impact: high · effort: 4h
- ✅ 🐌 Stream lag past ~500 chars: wordfix reruns on the whole text every 0.1 s frame; coalesce
  queued frames, fix only a live tail sized from measured cost

26.12.23 · impact: high · effort: 1h
- ✅ 🧊 CI caches never hit: each lives under its tag's ref, invisible to the next tag; build them on
  master (paths filter on natives, wheels, tinyasr-pipe) so tag runs restore from the default branch

26.12.27 · impact: med · effort: 4h
- 🎓 Explainer for the owner: how LoRA works, on our own case, GigaAM tuned to one voice; probably in
  `projects/explainers`

26.12.27 · impact: high · effort: 1w
- 🔁 Speaker training as a scheduled job: collect, label, train, gate, serve in rounds; clips from
  coderote and alisa alike (docs/speech-adapt.md)

26.12.28 · impact: high · effort: 1d
- 💾 Try llama.cpp's `--cache-disk` (b13372+) against our slot files; if it holds, delete ours, keep
  the wrappers ([gaps and test](docs/konyok.md#llamacpps-own-ssd-cache))

26.12.28 · impact: med · effort: 1h
- 📖 Prefill with `--ubatch-size 2048` against the default 512 on the Mac: tok/s and memory
  ([why](docs/konyok.md#prefill))

26.12.28 · impact: med · effort: 1h
- ⚖️ Measure `qwen4-q8` again without `--override-tensor`: the engram gather is not the cause
  ([why](docs/konyok.md#engram-on-the-cpu))

26.12.28 · impact: med · effort: 1d
- ✂️ Trimmed draft vocabulary for Qwen4's MTP head, as konyok does; after MTP is measured
  ([how](docs/konyok.md#decode))
