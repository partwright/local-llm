#!/usr/bin/env bash
# The wheel into $OUT, by default the lab's dist/local-llm/onnxruntime-musl/: build.sh inside the
# sherpa wheel's Alpine image on linux/arm64; 77 without Docker. Most of an hour, all onnxruntime.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${OUT:-}" ]; then
    # local-llm is its own repository inside the lab: the lab is the repository above it.
    lab=$(git -C "$(git rev-parse --show-toplevel)/.." rev-parse --show-toplevel)
    OUT="$lab/dist/local-llm/onnxruntime-musl"
fi
mkdir -p "$OUT"
command -v docker >/dev/null && docker info >/dev/null 2>&1 || { echo "wheel: Docker not running"; exit 77; }
# shellcheck source=../sherpa-onnx-musl/pins.env
source ../sherpa-onnx-musl/pins.env
# ccache: a named volume here, a host folder in CI, where the Actions cache keeps it across runs.
ccache=${CCACHE_HOST_DIR:-onnxruntime-musl-ccache}
[[ "$ccache" == /* ]] && mkdir -p "$ccache"
rm -f "$OUT"/*.whl "$OUT"/SHA256SUMS
# The wheels folder whole: build.sh reads the sherpa wheel's pins beside its own.
docker run --rm --platform linux/arm64 -e OUT=/out -e JOBS="${JOBS:-}" \
    -v "$(cd .. && pwd -P):/src:ro" -v "$OUT:/out" -v "$ccache:/ccache" "$ALPINE_IMAGE" \
    sh /src/onnxruntime-musl/build.sh
echo "built:"
find "$OUT" -type f | sed "s|^$OUT|  dist/local-llm/onnxruntime-musl|"
