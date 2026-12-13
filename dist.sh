#!/usr/bin/env bash
# The build: the server installs in place (install.sh), so the docs are the deliverable.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${LAB_DIST:-$(git rev-parse --show-toplevel)/dist/$(basename "$PWD")}"
mkdir -p "$OUT"

rm -rf "$OUT/docs"
cp -R docs "$OUT/docs"
cp CLAUDE.md "$OUT/CLAUDE.md"

echo "local-llm: shipped docs/ and CLAUDE.md to $OUT"
