#!/usr/bin/env bash
# Bench GGUFs one after another on a standalone llama-server on the serving Mac, beside
# local-llm's own: docs/bench.md. Each spec is <label>=<gguf in $DIR>=<template kwargs JSON>.
# Usage: bench/models.sh <trajectories> <out dir> <spec>...; BENCH_FLAGS adds bench.py run flags.
set -euo pipefail
# Absolute before the cd below.
traj=$(realpath "$1") out=$(mkdir -p "$2" && realpath "$2")
shift 2
cd "$(dirname "$0")"
HOST=${BENCH_HOST:-day}
PORT=11500
DIR='~/.cache/alisa-bench'
SERVER='~/Applications/LocalLLM.app/Contents/Resources/app/llama/llama-server'
ssh -fN -o ExitOnForwardFailure=yes -L "$PORT:127.0.0.1:$PORT" "$HOST" 2>/dev/null || true
for spec in "$@"; do
  label=${spec%%=*} rest=${spec#*=}
  gguf=${rest%%=*} kwargs=${rest#*=}
  ssh "$HOST" "cd $DIR && mkdir -p slots && { kill \$(cat server.pid) 2>/dev/null; sleep 2; } ; find slots -type f -delete
    nohup $SERVER -m $gguf --host 127.0.0.1 --port $PORT -c 16384 -np 1 -ngl 99 -fa on --jinja \
      --slot-save-path slots > server-$label.log 2>&1 & echo \$! > server.pid
    for i in \$(seq 180); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 1; done"
  python3 bench.py run "$traj" "http://127.0.0.1:$PORT" "$out/$label.jsonl" --memory-in-prefix \
    --kwargs "$kwargs" ${BENCH_FLAGS:-} > "$out/$label.log" 2>&1 || tail -3 "$out/$label.log"
  ssh "$HOST" /usr/bin/python3 - < ../../tools/temps.py | sed "s/^/$label after: /"
done
ssh "$HOST" "kill \$(cat $DIR/server.pid)" || true
python3 bench.py summary "$traj" "$out"/*.jsonl
