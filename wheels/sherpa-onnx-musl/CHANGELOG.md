# sherpa-onnx-musl

## Current state — 2026-12-22

sherpa-onnx 2.0.4's Python wheel for CPython 3.14 on musl aarch64, built in Docker from pinned
sources with a static onnxruntime 1.28.2.

- `./dist.sh` builds the wheel and its SHA256SUMS locally; `publish` builds twice on GitHub's arm64
  runners and releases only matching bytes, attested.
- Not yet: a published release; the static build checked on the emulator (the earlier build against
  Alpine's shared onnxruntime passed there); an upstream musl leg.
