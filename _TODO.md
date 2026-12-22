# _TODO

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
- 🧠 LRU GPU cache of the most used engram rows (72 B each, 16 hashed n-gram lookups a token),
  CPU on miss: Q8 weights on GPU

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
- 🔁 Saved conversations answer matched prefixes without a model call, or draft speculatively:
  first check llama.cpp's n-gram lookup cache in b12977's llama-server
