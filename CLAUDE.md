# sherpa-onnx-musl

A reproducible build of sherpa-onnx's Python wheel for CPython 3.14 on musl aarch64 (Alpine), with
onnxruntime built from source and linked statically, published as GitHub releases for local-llm's
GigaAM recogniser on the phone. Shell and Docker; public repository `partwright/sherpa-onnx-musl`.

## Commands

- `./check.sh` — syntax, shellcheck, and that every pin in `pins.env` is whole; seconds, no Docker.
- `./dist.sh` — the wheel and `SHA256SUMS` into `dist/sherpa-onnx-musl/`, about an hour in Docker
  (linux/arm64, native on Apple Silicon); 77 without Docker.
- The release: the `publish` workflow, started by hand on GitHub; never from the Mac.

## Layout

- [`pins.env`](pins.env) — every input: image digest, apk versions, source commits, release name.
- [`build.sh`](build.sh) — runs inside the container: onnxruntime, then sherpa-onnx, then
  auditwheel.
- [`.github/workflows/publish.yml`](.github/workflows/publish.yml) — two builds, compare, attest,
  release.

## Rules

- **Every input goes in `pins.env`, by digest, version or commit.** The release claims anyone can
  rebuild the same bytes; an unpinned input breaks that silently. `check.sh` refuses a pin in the
  workflow or an apk package without a version.
- **A new upstream tag or toolchain bump is a new `RELEASE`** (`<tag>-musl.N`); a published release
  is never replaced: local-llm pins its sha256.
- **By hand, after a build:** install the wheel into coderote's sysroot on the emulator and run
  local-llm's GigaAM probe (`docs/design.md`, Measured); the text must match the Mac's.

## Docs

- [docs/design.md](docs/design.md) — why build it, what each step and fix does, alternatives.
- [docs/release-notes.md](docs/release-notes.md) — the text each release carries.
