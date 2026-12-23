#!/usr/bin/env bash
# The owner's context into a built LocalLLM.app's rules: the release ships the placeholders, since
# the context lives in the lab's private tools/user-context. dist.sh and ship.sh run it; CI never.
# The renderer and local_llm come from this checkout, so nothing downloaded runs here; both are
# stdlib only, so any host with uv renders.
# Usage: context.sh LocalLLM.app
set -euo pipefail
cd "$(dirname "$0")"
app=${1:?usage: context.sh LocalLLM.app}
rules=$app/Contents/Resources/app/local_llm/prompt_rules
[ -d "$rules" ] || { echo "context: no prompt_rules in $app"; exit 1; }
command -v uv >/dev/null || { echo "context: uv not installed"; exit 77; }
lab=$(git -C .. rev-parse --show-toplevel)
PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 uv run --quiet --no-project --python "$(cat .python-version)" \
  python tools/render_context.py "$lab/tools/user-context" "$rules"
