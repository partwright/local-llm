#!/usr/bin/env bash
# The gate: script syntax and shellcheck, and that every pin is whole and in one place. The build
# itself is dist.sh, about an hour in Docker, so no gate runs it.
set -euo pipefail
cd "$(dirname "$0")"

sh -n build.sh
bash -n dist.sh check.sh
if command -v shellcheck >/dev/null; then
    shellcheck -x build.sh dist.sh check.sh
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
[[ "$RELEASE" == "${SHERPA_TAG#v}-musl."* ]] || { echo "RELEASE $RELEASE is not $SHERPA_TAG-musl.N" >&2; exit 1; }
# The workflow reads pins.env too: no image or version of its own.
if grep -nE 'alpine:|sha256:[0-9a-f]{64}' .github/workflows/*.yml; then
    echo "a pin in the workflow: keep it in pins.env" >&2
    exit 1
fi
grep -q -- '--require-hashes' build.sh || { echo "build.sh installs tools without hashes" >&2; exit 1; }
echo "pins: alpine digest, 2 commits, $(wc -w <<<"$APK_PACKAGES" | tr -d ' ') apk versions, release $RELEASE"
