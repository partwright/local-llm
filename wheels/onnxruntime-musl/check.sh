#!/usr/bin/env bash
# The wheel's gate, run by local-llm's: script syntax, shellcheck, hashed tools. Its pins are the
# sherpa wheel's, which that wheel's check.sh checks; the build is wheel.sh, most of an hour.
set -euo pipefail
cd "$(dirname "$0")"

sh -n build.sh
bash -n wheel.sh check.sh
if command -v shellcheck >/dev/null; then
    shellcheck -x build.sh wheel.sh check.sh
else
    echo "shellcheck not installed: syntax only" >&2
fi
grep -q -- '--require-hashes' build.sh || { echo "build.sh installs tools without hashes" >&2; exit 1; }
grep -q 'sherpa-onnx-musl/pins.env' build.sh || { echo "build.sh reads other pins" >&2; exit 1; }
echo "onnxruntime wheel: scripts and hashed tools"
