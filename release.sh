#!/usr/bin/env bash
# The phone's release assets into OUT (docs/releases.md): llama-server and tinyasr-pipe static, the
# musl site and the reading extra's site on top of it, the source, SHA256SUMS. publish.sh and CI run it; it runs wherever the toolchains are.
#   SHERPA_WHEELS=DIR  a directory with the musl sherpa-onnx wheel, or empty for wheel.sh to fill
#   ORT_WHEELS=DIR     a directory with the musl onnxruntime wheel, or empty for its wheel.sh
#   ORT_CCACHE_HOST_DIR=DIR  that wheel's compiler cache, apart from the sherpa wheel's
#   LLAMA_CACHE=DIR    a directory with llama-server built from natives/llama, or empty to fill
# Each cache holds an inputs.sha256 of what built it, the files CI keys it by: a stamp that does not
# match rebuilds, so a pin moved here can never ship the old build.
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

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
# The hash of the files under the given paths, names and contents both.
inputs() { find "$@" -type f | LC_ALL=C sort | while read -r f; do sha256 "$f"; done | sha256 | cut -c1-64; }
# fresh DIR PATH...: DIR's stamp names exactly these inputs.
fresh() { local dir=$1; shift; [ "$(cat "$dir/inputs.sha256" 2>/dev/null)" = "$(inputs "$@")" ]; }
stamp() { local dir=$1; shift; inputs "$@" >"$dir/inputs.sha256"; }

LLAMA_IN=(natives/llama wheels/sherpa-onnx-musl/pins.env)
SHERPA_IN=(wheels/sherpa-onnx-musl/pins.env wheels/sherpa-onnx-musl/build.sh
    wheels/sherpa-onnx-musl/build-requirements.txt)
ORT_IN=(wheels/sherpa-onnx-musl/pins.env wheels/onnxruntime-musl/build.sh
    wheels/onnxruntime-musl/build-requirements.txt)

mkdir -p "$LLAMA"
if [ ! -x "$LLAMA/llama-server" ] || ! fresh "$LLAMA" "${LLAMA_IN[@]}"; then
    rm -f "$LLAMA/llama-server" "$LLAMA/inputs.sha256"
    natives/llama/llama.sh "$LLAMA/llama-server"
    stamp "$LLAMA" "${LLAMA_IN[@]}"
fi
cp "$LLAMA/llama-server" "$OUT/llama-server-aarch64-musl"
tinyasr-pipe/build.sh --phone "$OUT/tinyasr-pipe-aarch64-musl" --force
rm -f "$OUT"/tinyasr-pipe-aarch64-musl.*  # build.sh's rebuild stamp

mkdir -p "$WHEELS"
if ! compgen -G "$WHEELS/sherpa_onnx-*musllinux*aarch64.whl" >/dev/null || ! fresh "$WHEELS" "${SHERPA_IN[@]}"; then
    rm -f "$WHEELS"/*.whl "$WHEELS/inputs.sha256"
    OUT=$WHEELS wheels/sherpa-onnx-musl/wheel.sh
    stamp "$WHEELS" "${SHERPA_IN[@]}"
fi
wheel=$(compgen -G "$WHEELS/sherpa_onnx-*musllinux*aarch64.whl" | head -1)
mkdir -p "$ORT"
if ! compgen -G "$ORT/onnxruntime-*musllinux*aarch64.whl" >/dev/null || ! fresh "$ORT" "${ORT_IN[@]}"; then
    rm -f "$ORT"/*.whl "$ORT/inputs.sha256"
    OUT=$ORT CCACHE_HOST_DIR=${ORT_CCACHE_HOST_DIR:-} wheels/onnxruntime-musl/wheel.sh
    stamp "$ORT" "${ORT_IN[@]}"
fi
ort=$(compgen -G "$ORT/onnxruntime-*musllinux*aarch64.whl" | head -1)

# Two sites from uv.lock's wheels for the phone's Python, by hash, sherpa-onnx and onnxruntime ours
# in place of PyPI's, which have no musl build: the base with the asr extra, which coderote ships,
# and the reading extra's files not in the base, which anketa unpacks beside it. No scripts: their
# shebangs name this host.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
site() {  # site DIR EXTRA...: the lock's wheels for those extras, our wheels among them
    local dir=$1 extras=() e
    shift
    for e in "$@"; do extras+=(--extra "$e"); done
    uv export --quiet --frozen --no-dev "${extras[@]}" --no-emit-project \
        --no-emit-package sherpa-onnx --no-emit-package sherpa-onnx-core \
        --no-emit-package onnxruntime -o "$work/requirements.txt"
    local pip=(uv pip install --quiet --target "$dir" --python-version "$(cat .python-version)"
        --python-platform aarch64-unknown-linux-musl --only-binary :all: --no-deps)
    "${pip[@]}" --require-hashes -r "$work/requirements.txt"
    "${pip[@]}" "$wheel" ${ort:+"$ort"}
    rm -rf "$dir/bin" "$dir/.lock"  # .lock: uv's, for the install only
}
(ort="" && site "$work/site" asr)
site "$work/full" asr reading
# The reading site: what the full install adds; a file both hold must be the same file.
python3 -I - "$work/site" "$work/full" "$work/site-reading" <<'EOF'
import filecmp, shutil, sys
from pathlib import Path

base, full, out = (Path(a) for a in sys.argv[1:])
for path in sorted(full.rglob("*")):
    if path.is_dir():
        continue
    rel = path.relative_to(full)
    if (base / rel).exists():
        if not filecmp.cmp(base / rel, path, shallow=False):
            sys.exit(f"release: {rel} differs between the base and the reading site")
        continue
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, out / rel)
missing = [p for p in base.rglob("*") if p.is_file() and not (full / p.relative_to(base)).exists()]
if missing:
    sys.exit(f"release: the reading install lacks {missing[0].relative_to(base)}")
EOF
# Sorted, owned by root, modes 644 and 755, dated by the commit: the same lock and wheels give the
# same archive.
archive() {  # archive NAME OUT: $work/NAME as NAME/ in OUT
    SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) python3 -I - "$work" "$1" "$2" <<'EOF'
import gzip, os, sys, tarfile
from pathlib import Path

root, name, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
epoch = int(os.environ["SOURCE_DATE_EPOCH"])

def clean(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = epoch
    info.mode = 0o755 if info.isdir() or info.mode & 0o100 else 0o644
    return info

with gzip.GzipFile(out, "wb", mtime=epoch) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
    for path in sorted((root / name).rglob("*")):
        tar.add(path, path.relative_to(root).as_posix(), recursive=False, filter=clean)
EOF
}
archive site "$OUT/site-cp314-musllinux-aarch64.tar.gz"
archive site-reading "$OUT/site-reading-cp314-musllinux-aarch64.tar.gz"

git archive --format=tar.gz -o "$OUT/local-llm-src.tar.gz" HEAD -- "${SRC[@]}"
(cd "$OUT" && sha256 llama-server-aarch64-musl tinyasr-pipe-aarch64-musl \
    site-cp314-musllinux-aarch64.tar.gz site-reading-cp314-musllinux-aarch64.tar.gz \
    local-llm-src.tar.gz >SHA256SUMS)
echo "release: $(git rev-parse --short HEAD), $(basename "$wheel"), $(basename "$ort")"
(cd "$OUT" && ls -l llama-server-aarch64-musl tinyasr-pipe-aarch64-musl ./*.tar.gz SHA256SUMS)
