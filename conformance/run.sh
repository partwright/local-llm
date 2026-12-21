#!/usr/bin/env bash
# The conformance suite against a live server; conformance/README.md has the flags.
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run pytest conformance -p no:cacheprovider "$@"
