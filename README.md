# sherpa-onnx for musl (Alpine) aarch64

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)'s Python package as a `musllinux_1_2_aarch64`
wheel for CPython 3.14, which upstream does not publish. onnxruntime is built from source and linked
into the extension statically; the wheel vendors only libstdc++ and libgcc_s. Speech recognition
only: no TTS, audio devices, servers, C API or executables.

Every input is pinned in [`pins.env`](pins.env), and each release is built twice on separate GitHub
runners, published only when both sha256 match, and carries a build-provenance attestation:

```
gh attestation verify sherpa_onnx-*.whl --repo partwright/sherpa-onnx-musl
```

To rebuild it yourself: Docker on an arm64 host, then `./dist.sh` (about an hour). Why each step is
there: [docs/design.md](docs/design.md). Licences: sherpa-onnx Apache-2.0, onnxruntime MIT; the
build scripts here are MIT ([LICENSE](LICENSE)).
