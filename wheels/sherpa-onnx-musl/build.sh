#!/bin/sh
# Inside ALPINE_IMAGE on aarch64 (wheel.sh starts it): onnxruntime built from source into one static
# archive, then sherpa-onnx's cp314 musllinux wheel linked against it, into $OUT. local-llm's
# docs/sherpa-musl.md has the reasons for each step.
set -eu
: "${OUT:?OUT names the directory the wheel goes to}"
HERE=$(cd "$(dirname "$0")" && pwd -P)
. "$HERE/pins.env"
# One compile job per 2 GiB: onnxruntime's kernels (cast_op.cc) take that much in cc1plus.
mem_jobs=$(awk '/MemTotal/ { print int($2 / 2097152) }' /proc/meminfo)
JOBS=${JOBS:-$(( mem_jobs < $(nproc) ? (mem_jobs > 0 ? mem_jobs : 1) : $(nproc) ))}
WORK=/work

# shellcheck disable=SC2086  # a list of name=version words
phase() { echo "== $(date -u +%T) $*"; }  # wheel.sh's log: where the time goes
phase toolchain
apk add -q --no-cache $APK_PACKAGES
mkdir -p "$WORK" "$OUT"
# Compiler cache: wheel.sh mounts a volume here, so a rebuild recompiles only what changed.
# Objects come out the same with or without it.
export CCACHE_DIR=${CCACHE_DIR:-/ccache} CCACHE_MAXSIZE=5G CCACHE_COMPILERCHECK=content

fetch() {  # <repo url> <tag> <commit> <dir>: a shallow tag checkout, refused unless it is the commit
    git -c advice.detachedHead=false clone -q --depth 1 --branch "$2" "$1" "$4"
    got=$(git -C "$4" rev-parse HEAD)
    [ "$got" = "$3" ] || { echo "$1 $2 is $got, pinned $3" >&2; exit 1; }
}

phase sources
fetch https://github.com/microsoft/onnxruntime "$ORT_TAG" "$ORT_COMMIT" "$WORK/ort"
fetch https://github.com/k2-fsa/sherpa-onnx "$SHERPA_TAG" "$SHERPA_COMMIT" "$WORK/sherpa"
# Zip and archive timestamps from the source, not the clock, so two builds can match.
SOURCE_DATE_EPOCH=$(git -C "$WORK/sherpa" log -1 --format=%ct)
export SOURCE_DATE_EPOCH
# Build paths out of __FILE__ strings and debug info.
MAP="-ffile-prefix-map=$WORK/=/"

# onnxruntime as static libraries; its own deps (abseil, protobuf, re2, onnx) come pinned by hash
# from its cmake/deps.txt, so nothing links Alpine's shared copies.
phase onnxruntime
"$WORK/ort/build.sh" --config Release --parallel "$JOBS" --skip_tests --skip_submodule_sync --use_cache \
    --compile_no_warning_as_error --cmake_generator Ninja --allow_running_as_root \
    --build_dir "$WORK/ort/build" \
    --cmake_extra_defines onnxruntime_BUILD_UNIT_TESTS=OFF CMAKE_POSITION_INDEPENDENT_CODE=ON \
    "CMAKE_C_FLAGS=$MAP" "CMAKE_CXX_FLAGS=$MAP" CMAKE_C_COMPILER_LAUNCHER=ccache
# A static build links nothing, so re2 (FetchContent, outside the default build) is never built,
# yet the regex ops call it: the wheel shipped with re2 undefined (v0.1.0) and failed at import.
cmake --build "$WORK/ort/build/Release" --target re2 --parallel "$JOBS"
# One archive of every static library the build made, test frameworks left out: sherpa-onnx's
# CMake takes a libonnxruntime.a from SHERPA_ONNXRUNTIME_LIB_DIR when no .so is there.
phase archive
mkdir -p "$WORK/ort-lib" "$WORK/ort-include"
{
    echo "CREATE $WORK/ort-lib/libonnxruntime.a"
    find "$WORK/ort/build/Release" -name '*.a' ! -name '*gtest*' ! -name '*gmock*' | sort |
        sed 's/^/ADDLIB /'
    echo SAVE
    echo END
} | ar -M
cp "$WORK/ort/include/onnxruntime/core/session/"*.h "$WORK/ort-include/"

cd "$WORK/sherpa"
# Release shared builds force LTO (CMakeLists.txt), which fails against Alpine's fortify headers:
# "inlining failed in call to always_inline vsnprintf: function body can be overwritten at link
# time". Fortify stays, LTO goes.
sed -i 's/set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)/set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)/' \
    CMakeLists.txt
grep -q 'set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)' CMakeLists.txt ||
    { echo "the LTO line moved: CMakeLists.txt not patched" >&2; exit 1; }
# With TTS off, the extension stubs TTS's names as None for __init__.py's one import, but upstream
# never stubbed GenerationConfig and OfflineTtsSupertonicModelConfig: import fails (v0.1.1's build).
stub='m.attr("SentencePieceTokenizer") = py::none();'
grep -qF "$stub" sherpa-onnx/python/csrc/sherpa-onnx.cc ||
    { echo "the TTS stubs moved: sherpa-onnx.cc not patched" >&2; exit 1; }
sed -i "s|$stub|$stub m.attr(\"GenerationConfig\") = py::none(); m.attr(\"OfflineTtsSupertonicModelConfig\") = py::none();|" \
    sherpa-onnx/python/csrc/sherpa-onnx.cc
export SHERPA_ONNXRUNTIME_LIB_DIR="$WORK/ort-lib" SHERPA_ONNXRUNTIME_INCLUDE_DIR="$WORK/ort-include"
# GCC 15 no longer pulls <cstdint> in through other headers; kaldi_native_io relies on it.
export CXXFLAGS="-include cstdint $MAP" CFLAGS="$MAP"
# Speech recognition from Python only: no TTS, devices, servers, C API or executables.
export SHERPA_ONNX_CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DSHERPA_ONNX_ENABLE_TTS=OFF -DSHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=OFF -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF -DSHERPA_ONNX_ENABLE_ALSA=OFF -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF -DSHERPA_ONNX_ENABLE_BINARY=OFF -DSHERPA_ONNX_ENABLE_C_API=OFF"
export SHERPA_ONNX_MAKE_ARGS="-j$JOBS"

phase sherpa-onnx
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install -q --require-hashes -r "$HERE/build-requirements.txt"
"$WORK/venv/bin/python" setup.py -q bdist_wheel --dist-dir "$WORK/raw"
# Vendors libstdc++ and libgcc_s only; onnxruntime is inside the extension.
phase auditwheel
"$WORK/venv/bin/auditwheel" repair --plat musllinux_1_2_aarch64 -w "$OUT" "$WORK/raw/"*.whl
"$WORK/venv/bin/auditwheel" show "$OUT/"*.whl
# The link allows undefined symbols, so only loading the extension proves the archive is whole.
phase import
python3 -m venv "$WORK/try"
"$WORK/try/bin/pip" install -q --no-deps --no-index "$OUT/"*.whl
(cd / && "$WORK/try/bin/python" -c "import sherpa_onnx; print('import sherpa_onnx', sherpa_onnx.__file__)")
ccache --show-stats | grep -E 'Hits|Misses' || true
phase done
cd "$OUT" && sha256sum ./*.whl | tee SHA256SUMS
