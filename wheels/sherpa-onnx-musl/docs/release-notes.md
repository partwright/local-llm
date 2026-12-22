sherpa-onnx's Python wheel for CPython 3.14 on musl aarch64 (Alpine 3.24 and later), with
onnxruntime built from source and linked statically. Speech recognition only.

Built twice from the inputs in `pins.env` at this tag; both builds matched byte for byte. Verify:

```
sha256sum -c SHA256SUMS
gh attestation verify sherpa_onnx-*.whl --repo partwright/sherpa-onnx-musl
```

Pin it with uv by URL and hash, for example in `pyproject.toml`:

```
[tool.uv.sources]
sherpa-onnx = { url = "https://github.com/partwright/sherpa-onnx-musl/releases/download/v<release>/<wheel>", marker = "sys_platform == 'linux' and platform_machine == 'aarch64'" }
```
