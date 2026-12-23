#!/usr/bin/env bash
# llama.cpp's llama-server as one static aarch64 musl executable at $1: on an aarch64 musl host with
# g++, cmake, ninja and patch, or inside the pinned Alpine image (llama.sh starts it).
set -euo pipefail
: "${1:?usage: build.sh OUT_FILE}"
here=$(cd "$(dirname "$0")" && pwd -P)
# shellcheck source=pins.env
source "$here/pins.env"
out=$1

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
url="https://github.com/ggml-org/llama.cpp/archive/$LLAMA_COMMIT.tar.gz"
# busybox wget with ssl_client where the image has no curl
if command -v curl >/dev/null; then curl -fsSL -o "$work/llama.tar.gz" "$url"
else wget -q -O "$work/llama.tar.gz" "$url"; fi
echo "$LLAMA_SHA256  $work/llama.tar.gz" | sha256sum -c - >/dev/null
mkdir "$work/src"
tar -xzf "$work/llama.tar.gz" -C "$work/src" --strip-components=1
patch -s -d "$work/src" -p1 < "$here/hwcap2-sme.patch"

# CPU only, no downloads, no TLS: the app hands it a model file and binds it to loopback.
# Dot product, half floats and int8 matrix multiply (i8mm): Cortex-A510/A710 and later; older cores
# die on SIGILL. KleidiAI's kernels pick SME at run time where the CPU has it. OpenMP off
# (docs/design-phone.md).
cmake -S "$work/src" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF -DGGML_CPU_KLEIDIAI=ON \
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16+i8mm -DCMAKE_EXE_LINKER_FLAGS=-static \
    "-DCMAKE_C_FLAGS=-ffile-prefix-map=$work/=/" "-DCMAKE_CXX_FLAGS=-ffile-prefix-map=$work/=/"
ninja -C "$work/build" llama-server
mkdir -p "$(dirname "$out")"
install -m 755 "$work/build/bin/llama-server" "$out"
strip "$out"
