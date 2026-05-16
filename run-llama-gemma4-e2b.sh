#!/usr/bin/env bash
set -euo pipefail

# Generic llama.cpp launcher for VoiceLite.
# Override any path/setting below with environment variables if needed.
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
MODEL_PATH="${MODEL_PATH:-$HOME/models/gemma-4-E2B-it-Q4_K_M.gguf}"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_ALIAS="${LLAMA_ALIAS:-local}"
LLAMA_CTX_SIZE="${LLAMA_CTX_SIZE:-1024}"
LLAMA_THREADS="${LLAMA_THREADS:-4}"
LLAMA_THREADS_BATCH="${LLAMA_THREADS_BATCH:-4}"
LLAMA_BATCH_SIZE="${LLAMA_BATCH_SIZE:-128}"
LLAMA_UBATCH_SIZE="${LLAMA_UBATCH_SIZE:-64}"

if [ ! -x "$LLAMA_SERVER" ]; then
  echo "llama-server not found or not executable: $LLAMA_SERVER"
  exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
  echo "GGUF model not found: $MODEL_PATH"
  exit 1
fi

exec "$LLAMA_SERVER" \
  --host "$LLAMA_HOST" \
  --port "$LLAMA_PORT" \
  --model "$MODEL_PATH" \
  --alias "$LLAMA_ALIAS" \
  --ctx-size "$LLAMA_CTX_SIZE" \
  --threads "$LLAMA_THREADS" \
  --threads-batch "$LLAMA_THREADS_BATCH" \
  --batch-size "$LLAMA_BATCH_SIZE" \
  --ubatch-size "$LLAMA_UBATCH_SIZE" \
  --parallel 1 \
  --reasoning off \
  --reasoning-budget 0
