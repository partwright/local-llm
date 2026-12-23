# The musl sherpa-onnx wheel: why we build it, and how

local-llm's `sherpa-onnx` recogniser (GigaAM v4) runs in the same server on the Mac and on the
phone, where the server runs on coderote's Alpine sysroot: CPython 3.14 on musl, aarch64, its site
installed from locked wheels with no compile step. sherpa-onnx publishes no musllinux wheel (PyPI,
every release through 2.0.4: manylinux and `android_24` only), and its CI skips musl on purpose
(`CIBW_SKIP: ... *-musllinux*`). Upstream's answer to musl
([#1980](https://github.com/k2-fsa/sherpa-onnx/issues/1980), open since 2025-03): it can follow once
onnxruntime ships a musl library, which onnxruntime does not. So
[`wheels/sherpa-onnx-musl/`](../wheels/sherpa-onnx-musl/) builds one, reproducibly, in Docker:
`./wheel.sh`, or `partlab rig sherpa-wheel`, about an hour, into `dist/local-llm/sherpa-onnx-musl/`.
CI builds it into each release's site ([releases.md](releases.md)), which coderote downloads.

## What the build does

[`build.sh`](../wheels/sherpa-onnx-musl/build.sh), in the Alpine image
[`pins.env`](../wheels/sherpa-onnx-musl/pins.env) names:

1. **onnxruntime from source, static.** The version upstream sherpa-onnx links (1.28.2). Its abseil,
   protobuf, re2 and onnx come from its own `cmake/deps.txt`, pinned by hash, and all of it merges
   into one `libonnxruntime.a`, which sherpa-onnx's CMake takes when its
   `SHERPA_ONNXRUNTIME_LIB_DIR` holds no `.so`. The wheel then carries one extension and vendors
   only libstdc++ and libgcc_s.
2. **sherpa-onnx at its tag**, the repo-root `setup.py`: one wheel, extension and Python together,
   with no `sherpa-onnx-core` dependency (upstream splits the two). Speech recognition only: TTS,
   diarization, audio devices, servers, the C API and the executables are off.
3. **auditwheel** tags it `musllinux_1_2_aarch64` and vendors the C++ runtime.

Two fixes, both upstream's code meeting Alpine 3.24's toolchain, not musl:

- **`-include cstdint`**: GCC 15 no longer pulls `<cstdint>` in through other headers, and
  kaldi_native_io's `text-utils.h` uses `int64_t` without it.
- **LTO off**: `CMakeLists.txt` forces `CMAKE_INTERPROCEDURAL_OPTIMIZATION ON` for every Release
  shared build, past any `-D`, and LTO fails against Alpine's fortify-headers ("inlining failed in
  call to always_inline vsnprintf: function body can be overwritten at link time"). The build
  patches that one line and stops if it moved. Fortify, a hardening check, stays.

## Reproducible, and checked

Every input is pinned in `pins.env`: the image by index digest, the toolchain by apk version, both
sources by full commit (a tag that moved fails the build), the Python build tools by hash
([`build-requirements.txt`](../wheels/sherpa-onnx-musl/build-requirements.txt)). Timestamps come
from `SOURCE_DATE_EPOCH`, the sherpa-onnx commit's time; `-ffile-prefix-map` keeps build paths out
of the binary. Two builds matching byte for byte: not yet checked.

re2 is built by name: onnxruntime fetches it outside its default build, and a static build links
nothing that pulls it in, so `libre2.a` never existed while the regex ops call it. The link allows
undefined symbols, so v0.1.0's wheel built, passed auditwheel and failed at import on the S26
(`re2::RE2::RE2` not found). The build now makes the `re2` target, then imports the wheel in the
same Alpine image and stops if that fails.

That check caught the next failure at once (v0.1.1): with TTS off the extension stubs TTS's names as
`None` for `__init__.py`'s single import, but upstream never stubbed `GenerationConfig` and
`OfflineTtsSupertonicModelConfig`. The build adds both stubs and stops if the stub list moved; the
two are the whole gap, found by comparing the import with every name the ungated sources define.

It began as a public repository of its own, built twice on GitHub's arm64 runners and attested.
local-llm is public now, so the same runners build it for each release, cached by its pins.

## Alternatives weighed

| Option                                                                | Why not                                                                                                                                                                                                          |
|-----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Alpine's `onnxruntime` package, vendored by auditwheel                | works (built 2026-12-22, GigaAM gave the Mac's text), but 29 MB with abseil, protobuf, re2 and icu as separate libraries, onnxruntime stored three times (zip has no symlinks), and tied to Alpine's build of it |
| A third-party static musl onnxruntime (RouHim/onnxruntime-static)     | MIT and attested, but one maintainer and an archive whose contents its page does not state; ours costs an hour of Docker                                                                                         |
| Upstream's glibc binary under Alpine's `gcompat`, as a helper process | no wheel to build, but a second adapter beside `sherpa.py`, words fixed at start instead of per utterance, gcompat in coderote's sysroot, and untested                                                           |
| Our own static helper on tinyasr-pipe's protocol                      | the same onnxruntime work plus C code, and the Mac and phone would take different paths                                                                                                                          |
| Nothing: coderote keeps GigaAM in-process in Kotlin                   | then the server on the phone has no GigaAM, and speech.md's one path for every client breaks                                                                                                                     |

## Measured

The vendored-Alpine experiment on the Android emulator ([design-phone.md](design-phone.md)): imports
in coderote's sysroot, the Pushkin clip gives the Mac's exact text, 1.75 ms added a 0.1 s frame over
the server's WebSocket. The static build's size and the same checks: [CHANGELOG.md](../CHANGELOG.md)
once run.
