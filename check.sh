#!/usr/bin/env bash
# Every check that needs no model: lint, format, types, tests.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --quiet
bash -n probes/bench/models.sh
uvx ruff check local_llm tests probes
uvx ruff format --check local_llm tests
uvx pyright
uv run pytest -q
