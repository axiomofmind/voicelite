#!/usr/bin/env bash
set +e

APP_DIR="${VOICELITE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
VOICE_SCRIPT="${VOICE_SCRIPT:-$APP_DIR/voicelite.py}"
LOG_DIR="${VOICELITE_LOG_DIR:-$APP_DIR/logs}"
LLAMA_PID="${LLAMA_PID:-$LOG_DIR/llama-server.pid}"

if [ -f "$LLAMA_PID" ]; then
  pid="$(cat "$LLAMA_PID" 2>/dev/null)"
  if [ -n "$pid" ]; then
    kill "$pid" 2>/dev/null || true
  fi
fi

pkill -f "$VOICE_SCRIPT" 2>/dev/null || true
pkill -f "$APP_DIR/run-voicelite.sh" 2>/dev/null || true
pkill -f "$APP_DIR/run-llama-gemma4-e2b.sh" 2>/dev/null || true
pkill -f 'llama-server.*gemma-4-E2B-it' 2>/dev/null || true

sleep 1

pkill -9 -f "$VOICE_SCRIPT" 2>/dev/null || true
pkill -9 -f "$APP_DIR/run-voicelite.sh" 2>/dev/null || true
pkill -9 -f "$APP_DIR/run-llama-gemma4-e2b.sh" 2>/dev/null || true
pkill -9 -f 'llama-server.*gemma-4-E2B-it' 2>/dev/null || true

rm -f "$LLAMA_PID"
echo "VoiceLite stopped."
