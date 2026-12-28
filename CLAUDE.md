# local-llm

Local model serving on the owner's second MacBook; [docs/README.md](docs/README.md) has the setup
and its reasons. Public repository, checked out inside the lab.

- Before designing or changing anything around llama-server (slots, caches, drafts, flags, speed),
  read what llama.cpp merged since our pin, `LLAMA_BUILD` in [`dist.sh`](dist.sh): the commits, then
  `tools/server/README.md` and `common/arg.cpp` on master. Say what it already does before building
  our own: its `--cache-disk` landed while we kept our own slot files
  ([docs/konyok.md](docs/konyok.md#llamacpps-own-ssd-cache)).
- Weights, slot files and logs live in `~/.config/partlab/local-llm/` on the serving Mac, never in
  the app; never delete `models/` while `llama-server` runs: it maps the files, and a deleted one
  only lives until the next restart.
- `partlab deploy local-llm:work` ships LocalLLM.app to the second MacBook
  ([docs/README.md](docs/README.md#deploy)); the build's own scratch is the ignored `.cache/`.
- Numbers in the docs are measured; a new one names how it was measured.
- `GET /admin/models` reports each model's `capabilities` as llama-server runs it (vision only with
  a projector flag), derived from its entry, never typed by hand; a capability found by checking the
  running server, not yet derived, gets a derivation and a test.
- [`wheels/sherpa-onnx-musl/`](wheels/sherpa-onnx-musl) builds the phone's sherpa-onnx wheel. Every
  input goes in its `pins.env` by digest, version or commit; its `check.sh`, run by ours, refuses an
  apk package without a version. After a build, by hand: install the wheel into coderote's sysroot
  on the emulator and run the GigaAM probe; the text must match the Mac's.
- [`wheels/onnxruntime-musl/`](wheels/onnxruntime-musl) builds the phone's onnxruntime wheel for the
  readers from the sherpa wheel's `pins.env`, so both build one onnxruntime source. After a build,
  by hand: `probes/reading.py` against the server in coderote's sysroot on the emulator must PASS
  ([docs/reading.md](docs/reading.md)).
- [`tinyasr-pipe/`](tinyasr-pipe) is tinyasr's helper for the Mac and, built with `--phone`, for
  coderote; tinyasr is vendored with `tinyasr.patch`, which a pin move reapplies
  ([docs/speech.md](docs/speech.md)).
- The phone's natives and site, and the Mac's LocalLLM.app, ship as release assets that
  `release.yml` builds and publishes only on a `v<version>` tag, which `publish.sh <version>` checks
  and pushes; master builds nothing ([docs/releases.md](docs/releases.md)). The phone's asset names
  are coderote's contract, so a rename is a change in both repositories.
- No employer names, namespaces or credentials in any file: the relay takes its namespace from
  `RELAY_NS`.
