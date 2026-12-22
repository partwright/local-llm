#!/usr/bin/env bash
# Every check that needs no model: lint, format, types, tests, the helper's own tests.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --quiet
bash -n probes/bench/models.sh conformance/run.sh tinyasr-pipe/build.sh
(cd tinyasr-pipe && cargo test --quiet --locked)
wheels/sherpa-onnx-musl/check.sh
uvx ruff check local_llm tests probes conformance
uvx ruff format --check local_llm tests conformance
uvx pyright
uv run pytest -q
