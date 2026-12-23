#!/usr/bin/env bash
# The phone's release assets into OUT (docs/releases.md): llama-server and tinyasr-pipe static, the
# musl site, the source, SHA256SUMS. publish.sh and CI run it; it runs wherever the toolchains are.
#   SHERPA_WHEELS=DIR  a directory with the musl sherpa-onnx wheel, or empty for wheel.sh to fill
#   ORT_WHEELS=DIR     a directory with the musl onnxruntime wheel, or empty for its wheel.sh
#   ORT_CCACHE_HOST_DIR=DIR  that wheel's compiler cache, apart from the sherpa wheel's
#   LLAMA_CACHE=DIR    a directory with llama-server built from natives/llama, or empty to fill
# 77 when a toolchain is missing: uv, cargo with the musl target, an aarch64 musl g++ or Docker.
set -euo pipefail
cd "$(dirname "$0")"
: "${1:?usage: release.sh OUT}"
mkdir -p "$1"
OUT=$(cd "$1" && pwd -P)
SRC=(local_llm config.toml platforms)
here=$(pwd -P)
WHEELS=${SHERPA_WHEELS:-$here/.cache/release/sherpa}
ORT=${ORT_WHEELS:-$here/.cache/release/onnxruntime}
LLAMA=${LLAMA_CACHE:-$here/.cache/release/llama}

command -v uv >/dev/null || { echo "release: uv not installed"; exit 77; }
# The source asset is HEAD, so an uncommitted change would ship under a commit that lacks it.
git diff --quiet HEAD -- "${SRC[@]}" ||
    { echo "release: uncommitted changes in ${SRC[*]}"; exit 1; }
rm -f "$OUT"/*-aarch64-musl "$OUT"/*.tar.gz "$OUT"/SHA256SUMS

# CI keys the cache by what the build reads; locally, delete it after changing natives/llama.
[ -x "$LLAMA/llama-server" ] || natives/llama/llama.sh "$LLAMA/llama-server"
cp "$LLAMA/llama-server" "$OUT/llama-server-aarch64-musl"
tinyasr-pipe/build.sh --phone "$OUT/tinyasr-pipe-aarch64-musl" --force
rm -f "$OUT"/tinyasr-pipe-aarch64-musl.*  # build.sh's rebuild stamp

mkdir -p "$WHEELS"
if ! compgen -G "$WHEELS/sherpa_onnx-*musllinux*aarch64.whl" >/dev/null; then
    OUT=$WHEELS wheels/sherpa-onnx-musl/wheel.sh
fi
wheel=$(compgen -G "$WHEELS/sherpa_onnx-*musllinux*aarch64.whl" | head -1)
mkdir -p "$ORT"
if ! compgen -G "$ORT/onnxruntime-*musllinux*aarch64.whl" >/dev/null; then
    OUT=$ORT CCACHE_HOST_DIR=${ORT_CCACHE_HOST_DIR:-} wheels/onnxruntime-musl/wheel.sh
fi
ort=$(compgen -G "$ORT/onnxruntime-*musllinux*aarch64.whl" | head -1)

# The site: uv.lock's wheels for the phone's Python by hash, sherpa-onnx and onnxruntime ours in
# place of PyPI's sherpa-onnx, sherpa-onnx-core and onnxruntime, which have no musl build. No
# scripts: their shebangs name this host.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
uv export --quiet --frozen --no-dev --extra asr --extra reading --no-emit-project \
    --no-emit-package sherpa-onnx --no-emit-package sherpa-onnx-core --no-emit-package onnxruntime \
    -o "$work/requirements.txt"
pip=(uv pip install --quiet --target "$work/site" --python-version "$(cat .python-version)"
    --python-platform aarch64-unknown-linux-musl --only-binary :all: --no-deps)
"${pip[@]}" --require-hashes -r "$work/requirements.txt"
"${pip[@]}" "$wheel" "$ort"
rm -rf "$work/site/bin" "$work/site/.lock"  # .lock: uv's, for the install only
# Sorted, owned by root, modes 644 and 755, dated by the commit: the same lock and wheel give the
# same archive.
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) \
    python3 -I - "$work" "$OUT/site-cp314-musllinux-aarch64.tar.gz" <<'EOF'
import gzip, os, sys, tarfile
from pathlib import Path

root, out, epoch = Path(sys.argv[1]), sys.argv[2], int(os.environ["SOURCE_DATE_EPOCH"])

def clean(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = epoch
    info.mode = 0o755 if info.isdir() or info.mode & 0o100 else 0o644
    return info

with gzip.GzipFile(out, "wb", mtime=epoch) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
    for path in sorted((root / "site").rglob("*")):
        tar.add(path, path.relative_to(root).as_posix(), recursive=False, filter=clean)
EOF

git archive --format=tar.gz -o "$OUT/local-llm-src.tar.gz" HEAD -- "${SRC[@]}"
(cd "$OUT" && sha256sum llama-server-aarch64-musl tinyasr-pipe-aarch64-musl \
    site-cp314-musllinux-aarch64.tar.gz local-llm-src.tar.gz >SHA256SUMS)
echo "release: $(git rev-parse --short HEAD), $(basename "$wheel"), $(basename "$ort")"
(cd "$OUT" && ls -l llama-server-aarch64-musl tinyasr-pipe-aarch64-musl ./*.tar.gz SHA256SUMS)
