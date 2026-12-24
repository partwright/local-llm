#!/usr/bin/env bash
# partlab deploy local-llm:work: replace LocalLLM.app on the host and reinstall its agents;
# install.sh waits for the restarted proxy's health.
#   ship.sh           the release v<pyproject version> (release.yml), checked against SHA256SUMS
#   ship.sh --local   a build here with dist.sh (arm64 macOS)
# Either way context.sh renders the owner's context into the app before it leaves. 77 when the
# release is unreachable or a tool is missing.
set -euo pipefail
cd "$(dirname "$0")"
# The ssh alias of the second MacBook; ~/.ssh/config holds the user and the key.
HOST=day
# The public repository whose releases carry the app (docs/releases.md).
REPO=partwright/local-llm
ASSET=LocalLLM-macos-arm64.tar.gz
out=$PWD/.cache/build/dist
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

case "${1:-}" in
  --local) LAB_DIST=$out ./dist.sh ;;
  "")
    command -v curl >/dev/null || { echo "ship: curl not installed"; exit 77; }
    tag=v$(awk -F'"' '/^version/ {print $2; exit}' pyproject.toml)
    url=https://github.com/$REPO/releases/download/$tag
    dl=$PWD/.cache/build/release/$tag
    mkdir -p "$dl"
    fetch() { curl -fsSL --retry 3 -o "$dl/$1.part" "$url/$1" && mv "$dl/$1.part" "$dl/$1"; }
    fetch SHA256SUMS || { echo "ship: release $tag unreachable at $url"; exit 77; }
    want=$(awk -v name="$ASSET" '$2 == name {print $1}' "$dl/SHA256SUMS")
    [ -n "$want" ] || { echo "ship: release $tag has no $ASSET in SHA256SUMS"; exit 1; }
    # a download kept from an earlier deploy of this tag counts only if it still matches
    if [ ! -f "$dl/$ASSET" ] || [ "$(sha256 "$dl/$ASSET")" != "$want" ]; then
      fetch "$ASSET" || { echo "ship: $ASSET of $tag unreachable"; exit 77; }
    fi
    [ "$(sha256 "$dl/$ASSET")" = "$want" ] || { echo "ship: $ASSET does not match SHA256SUMS of $tag"; exit 1; }
    rm -rf "$out" && mkdir -p "$out"
    tar -xzf "$dl/$ASSET" -C "$out"
    ./context.sh "$out/LocalLLM.app"
    echo "ship: $tag's LocalLLM.app ($(du -sh "$out/LocalLLM.app" | cut -f1)), context rendered"
    ;;
  *) echo "usage: ship.sh [--local]"; exit 2 ;;
esac
rsync -a --delete "$out/LocalLLM.app/" "$HOST:Applications/LocalLLM.app/"
ssh "$HOST" Applications/LocalLLM.app/Contents/Resources/install.sh
