#!/usr/bin/env bash
# The wheel into $OUT, by default the lab's dist/local-llm/sherpa-onnx-musl/: build.sh inside
# pins.env's Alpine image on linux/arm64, native on Apple Silicon and arm64 runners; 77 without
# Docker. About an hour, most of it onnxruntime.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${OUT:-}" ]; then
    # local-llm is its own repository inside the lab: the lab is the repository above it.
    lab=$(git -C "$(git rev-parse --show-toplevel)/.." rev-parse --show-toplevel)
    OUT="$lab/dist/local-llm/sherpa-onnx-musl"
fi
mkdir -p "$OUT"
command -v docker >/dev/null && docker info >/dev/null 2>&1 || { echo "wheel: Docker not running"; exit 77; }
# shellcheck source=pins.env
source pins.env
# ccache: a named volume here, a host folder in CI, where the Actions cache keeps it across runs.
ccache=${CCACHE_HOST_DIR:-sherpa-onnx-musl-ccache}
[[ "$ccache" == /* ]] && mkdir -p "$ccache"
rm -f "$OUT"/*.whl "$OUT"/SHA256SUMS
docker run --rm --platform linux/arm64 -e OUT=/out -e JOBS="${JOBS:-}" \
    -v "$(pwd -P):/src:ro" -v "$OUT:/out" -v "$ccache:/ccache" "$ALPINE_IMAGE" sh /src/build.sh
echo "built:"
find "$OUT" -type f | sed "s|^$OUT|  dist/local-llm/sherpa-onnx-musl|"
