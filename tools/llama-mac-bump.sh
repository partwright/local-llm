#!/usr/bin/env bash
# Moves dist.sh to llama.cpp release BUILD (such as b13638): its build number and the macOS
# tarball's sha256, read from GitHub's release metadata and checked against the downloaded file.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:?usage: tools/llama-mac-bump.sh BUILD}
asset=llama-$build-bin-macos-arm64.tar.gz
url=https://github.com/ggml-org/llama.cpp/releases/download/$build/$asset
api=https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$build
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi; }

meta=$(curl -fsSL "$api") || { echo "$build: no release metadata (no such build, or GitHub unreachable)"; exit 1; }
listed=$(printf '%s' "$meta" | python3 -I -c '
import json, sys
name = sys.argv[1]
for a in json.load(sys.stdin)["assets"]:
    if a["name"] == name:
        print((a.get("digest") or "").removeprefix("sha256:"))
' "$asset")
[ -n "$listed" ] || { echo "$build: no $asset with a digest in the release"; exit 1; }
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
curl -fsSL -o "$work/$asset" "$url"
got=$(sum "$work/$asset" | cut -d' ' -f1)
[ "$got" = "$listed" ] || { echo "$asset hashes to $got, GitHub lists $listed"; exit 1; }

sed -i.bak -e "s/^LLAMA_BUILD=.*/LLAMA_BUILD=$build/" -e "s/^LLAMA_SHA256=.*/LLAMA_SHA256=$got/" dist.sh
rm dist.sh.bak
echo "dist.sh: llama.cpp $build, $got"
echo "Measured numbers in docs/ name the old build: re-measure or say which build they are from."
