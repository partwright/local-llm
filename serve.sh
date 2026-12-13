#!/usr/bin/env bash
# llama-server for Qwen4-35B-A3B: a few compute slots, every idle client's state saved to SSD by
# proxy.py and restored for its next turn. Weights, slot files and logs live under .cache/.
# Usage: serve.sh [q4|q8] [slots] [extra llama-server flags]; EFFORT, PER_SLOT, KV_TYPE,
# ENGRAM (gpu|cpu), ENGRAM_FILE, LOG_DIR from the env.
set -euo pipefail
quant=${1:-q4}
slots=${2:-2}
[ $# -ge 2 ] && shift 2 || shift $#
here=$(cd "$(dirname "$0")" && pwd)
models=$here/.cache/models/Qwen4-35B-A3B-GGUF
# The engram shard goes beside the weights. On the GPU (`gpu`) decode has no per-layer CPU
# round trip, which capped it near 10 tok/s a sequence; on the CPU (`cpu`) it is mmapped from SSD
# and the Metal working set stays small. Q4 weights + IQ4_NL engram fit the GPU, Q8 do not.
engram_place=${ENGRAM:-gpu}
case $quant in
  q4) model=$models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
      engram=${ENGRAM_FILE:-$models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file} ;;
  q8) model=$models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
      engram=${ENGRAM_FILE:-$models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf} ;;
  *) echo "quant q4|q8" >&2; exit 2 ;;
esac
placement=()
[ "$engram_place" = cpu ] && placement=(--lazy-mode on --override-tensor per_layer_token_embd=CPU)
per_slot=${PER_SLOT:-131072}
kv_type=${KV_TYPE:-q8_0}  # q8_0 frees RAM for the engram's page cache
slot_dir=$here/.cache/slots
log_dir=${LOG_DIR:-$here/.cache/logs}
mkdir -p "$slot_dir" "$log_dir"
exec llama-server \
  --model "$model" --shard "$engram" --alias qwen4-128k \
  --host 127.0.0.1 --port 11435 \
  --parallel "$slots" --ctx-size $((slots * per_slot)) \
  --flash-attn on --cache-ram 0 --cache-type-k "$kv_type" --cache-type-v "$kv_type" \
  --slot-save-path "$slot_dir" \
  --load-mode mmap ${placement[@]+"${placement[@]}"} \
  --reasoning-effort "${EFFORT:-high}" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --metrics --log-file "$log_dir/server.log" \
  "$@"
