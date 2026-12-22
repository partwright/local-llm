#!/usr/bin/env bash
# The wheel's gate, run by local-llm's: script syntax, shellcheck, and that every pin is whole. The
# build itself is wheel.sh, about an hour in Docker, so no gate runs it.
set -euo pipefail
cd "$(dirname "$0")"

sh -n build.sh
bash -n wheel.sh check.sh
if command -v shellcheck >/dev/null; then
    shellcheck -x build.sh wheel.sh check.sh
else
    echo "shellcheck not installed: syntax only" >&2
fi

# shellcheck source=pins.env
source pins.env
[[ "$ALPINE_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]] || { echo "ALPINE_IMAGE not pinned by digest" >&2; exit 1; }
for commit in "$ORT_COMMIT" "$SHERPA_COMMIT"; do
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "not a full commit: $commit" >&2; exit 1; }
done
for package in $APK_PACKAGES; do
    [[ "$package" == *=* ]] || { echo "apk package without a version: $package" >&2; exit 1; }
done
grep -q -- '--require-hashes' build.sh || { echo "build.sh installs tools without hashes" >&2; exit 1; }
echo "pins: alpine digest, 2 commits, $(wc -w <<<"$APK_PACKAGES" | tr -d ' ') apk versions"
