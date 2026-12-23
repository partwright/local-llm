#!/usr/bin/env bash
# llama-server for the phone at $1 (docs/releases.md): build.sh on this host when it is aarch64 musl
# with the toolchain, else inside pins.env's Alpine image in Docker; 77 with neither.
set -euo pipefail
: "${1:?usage: llama.sh OUT_FILE}"
here=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$(dirname "$1")"
out=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")

if [[ "$(g++ -dumpmachine 2>/dev/null)" == aarch64-*-linux-musl ]] &&
    command -v cmake >/dev/null && command -v ninja >/dev/null && command -v patch >/dev/null; then
    exec "$here/build.sh" "$out"
fi
command -v docker >/dev/null && docker info >/dev/null 2>&1 ||
    { echo "llama: no aarch64 musl toolchain and no Docker"; exit 77; }
# shellcheck source=../../wheels/sherpa-onnx-musl/pins.env
source "$here/../../wheels/sherpa-onnx-musl/pins.env"
docker run --rm --platform linux/arm64 -e APK_PACKAGES="$APK_PACKAGES" \
    -v "$here:/llama:ro" -v "$(dirname "$out"):/out" "$ALPINE_IMAGE" \
    sh -euc "apk add -q --no-cache \$APK_PACKAGES && bash /llama/build.sh /out/$(basename "$out")"
