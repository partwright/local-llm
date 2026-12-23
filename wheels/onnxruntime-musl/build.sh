#!/bin/sh
# Inside the sherpa wheel's Alpine image on aarch64 (wheel.sh starts it): onnxruntime's own Python
# wheel, built from the same pinned source as the sherpa wheel's static library, repaired to
# musllinux_1_2_aarch64 and run once, into $OUT. local-llm's docs/reading.md has the reasons.
set -eu
: "${OUT:?OUT names the directory the wheel goes to}"
HERE=$(cd "$(dirname "$0")" && pwd -P)
# One onnxruntime for the phone: the sherpa wheel's pins are this wheel's pins.
. "$HERE/../sherpa-onnx-musl/pins.env"
# One compile job per 2 GiB: onnxruntime's kernels (cast_op.cc) take that much in cc1plus.
mem_jobs=$(awk '/MemTotal/ { print int($2 / 2097152) }' /proc/meminfo)
JOBS=${JOBS:-$(( mem_jobs < $(nproc) ? (mem_jobs > 0 ? mem_jobs : 1) : $(nproc) ))}
WORK=/work

phase() { echo "== $(date -u +%T) $*"; }  # wheel.sh's log: where the time goes
phase toolchain
# shellcheck disable=SC2086  # a list of name=version words
apk add -q --no-cache $APK_PACKAGES
mkdir -p "$WORK" "$OUT"
export CCACHE_DIR=${CCACHE_DIR:-/ccache} CCACHE_MAXSIZE=5G CCACHE_COMPILERCHECK=content

phase sources
git -c advice.detachedHead=false clone -q --depth 1 --branch "$ORT_TAG" \
    https://github.com/microsoft/onnxruntime "$WORK/ort"
got=$(git -C "$WORK/ort" rev-parse HEAD)
[ "$got" = "$ORT_COMMIT" ] || { echo "onnxruntime $ORT_TAG is $got, pinned $ORT_COMMIT" >&2; exit 1; }
SOURCE_DATE_EPOCH=$(git -C "$WORK/ort" log -1 --format=%ct)
export SOURCE_DATE_EPOCH
MAP="-ffile-prefix-map=$WORK/=/"

# The build's Python is the one the wheel is for: Alpine's 3.14, with numpy for the bindings.
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install -q --require-hashes -r "$HERE/build-requirements.txt"

# The default CPU build with the Python bindings; deps come pinned from its cmake/deps.txt.
phase onnxruntime
"$WORK/venv/bin/python" "$WORK/ort/tools/ci_build/build.py" --config Release --parallel "$JOBS" \
    --skip_tests --skip_submodule_sync --use_cache --compile_no_warning_as_error \
    --cmake_generator Ninja --allow_running_as_root --build_wheel \
    --build_dir "$WORK/ort/build" \
    --cmake_extra_defines onnxruntime_BUILD_UNIT_TESTS=OFF \
    "CMAKE_C_FLAGS=$MAP" "CMAKE_CXX_FLAGS=$MAP" CMAKE_C_COMPILER_LAUNCHER=ccache

# Vendors libstdc++ and libgcc_s; the runtime is inside the extension.
phase auditwheel
"$WORK/venv/bin/auditwheel" repair --plat musllinux_1_2_aarch64 -w "$OUT" \
    "$WORK/ort/build/Release/dist/"*.whl
"$WORK/venv/bin/auditwheel" show "$OUT/"*.whl

# Loading proves the link; a session on one of the source's test models proves the kernels.
phase run
"$WORK/venv/bin/pip" install -q --no-deps --no-index "$OUT/"*.whl
(cd / && "$WORK/venv/bin/python" - "$WORK/ort/onnxruntime/test/testdata/mul_1.onnx" <<'EOF'
import sys

import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
x = np.ones((3, 2), np.float32)
print("onnxruntime", ort.__version__, session.run(None, {session.get_inputs()[0].name: x})[0].ravel())
EOF
)
ccache --show-stats | grep -E 'Hits|Misses' || true
phase done
cd "$OUT" && sha256sum ./*.whl | tee SHA256SUMS
