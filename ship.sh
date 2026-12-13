#!/usr/bin/env bash
# partlab deploy local-llm:work: build LocalLLM.app here, replace the one on the host, reinstall
# its agents; install.sh waits for the restarted proxy's health.
set -euo pipefail
cd "$(dirname "$0")"
# The ssh alias of the work MacBook; ~/.ssh/config holds the user and the key.
HOST=work-mac
out=$PWD/.cache/build/dist

LAB_DIST=$out ./dist.sh
rsync -a --delete "$out/LocalLLM.app/" "$HOST:Applications/LocalLLM.app/"
ssh "$HOST" Applications/LocalLLM.app/Contents/Resources/install.sh
