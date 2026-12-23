#!/usr/bin/env bash
# Every check that needs no model: lint, format, types, tests, the helper's own tests, the pins.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --quiet
bash -n probes/bench/models.sh conformance/run.sh tinyasr-pipe/build.sh release.sh publish.sh dist.sh context.sh ship.sh \
  natives/llama/*.sh tools/llama-mac-bump.sh
# shellcheck source=natives/llama/pins.env
(source natives/llama/pins.env && [[ "$LLAMA_COMMIT" =~ ^[0-9a-f]{40}$ && "$LLAMA_SHA256" =~ ^[0-9a-f]{64}$ ]]) ||
  { echo "natives/llama/pins.env: not a full commit and sha256"; exit 1; }
(cd tinyasr-pipe && cargo test --quiet --locked)
wheels/sherpa-onnx-musl/check.sh
wheels/onnxruntime-musl/check.sh
uvx ruff check local_llm tests probes conformance
uvx ruff format --check local_llm tests conformance
uvx pyright
uv run pytest -q
