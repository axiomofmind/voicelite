#!/usr/bin/env bash
set -euo pipefail

# Share-friendly launcher settings.
# If this script lives beside voicelite.py, no path edits are needed.
APP_DIR="${VOICELITE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
VOICE_SCRIPT="${VOICE_SCRIPT:-$APP_DIR/voicelite.py}"
VENV_DIR="${VOICELITE_VENV:-$HOME/venvs/voice5}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"
LLAMA_HEALTH_URL="${LLAMA_HEALTH_URL:-http://127.0.0.1:8080/health}"
LOG_DIR="${VOICELITE_LOG_DIR:-$APP_DIR/logs}"
LLAMA_LOG="${LLAMA_LOG:-$LOG_DIR/llama-server.log}"
LLAMA_PID="${LLAMA_PID:-$LOG_DIR/llama-server.pid}"
VOICE_SERVICE="${VOICE_SERVICE:-voice5.service}"

LLAMA_START_SCRIPT="${LLAMA_START_SCRIPT:-}"
if [ -z "$LLAMA_START_SCRIPT" ]; then
  if [ -x "$APP_DIR/run-llama-gemma4-e2b.sh" ]; then
    LLAMA_START_SCRIPT="$APP_DIR/run-llama-gemma4-e2b.sh"
  elif [ -x "$APP_DIR/scripts/run-llama-gemma4-e2b.sh" ]; then
    LLAMA_START_SCRIPT="$APP_DIR/scripts/run-llama-gemma4-e2b.sh"
  else
    LLAMA_START_SCRIPT="$APP_DIR/run-llama-gemma4-e2b.sh"
  fi
fi

mkdir -p "$LOG_DIR"

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet "$VOICE_SERVICE"; then
  echo "$VOICE_SERVICE is active and may already own the mic/speaker."
  echo "Stop it first with: systemctl --user stop $VOICE_SERVICE"
  exit 1
fi

if ! curl -fs --max-time 2 "$LLAMA_HEALTH_URL" >/dev/null 2>&1; then
  if [ ! -x "$LLAMA_START_SCRIPT" ]; then
    echo "llama-server is not running, and start script was not found/executable: $LLAMA_START_SCRIPT"
    echo "Set LLAMA_START_SCRIPT or place run-llama-gemma4-e2b.sh beside this launcher."
    exit 1
  fi

  echo "Starting local Gemma 4 E2B llama-server..."
  nohup "$LLAMA_START_SCRIPT" > "$LLAMA_LOG" 2>&1 &
  echo $! > "$LLAMA_PID"

  echo "Waiting for llama-server..."
  for _ in $(seq 1 90); do
    if curl -fs --max-time 2 "$LLAMA_HEALTH_URL" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

if ! curl -fs --max-time 2 "$LLAMA_HEALTH_URL" >/dev/null 2>&1; then
  echo "llama-server did not become healthy. See: $LLAMA_LOG"
  exit 1
fi

if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python venv not found or not executable: $PYTHON_BIN"
  echo "Set VOICELITE_VENV or PYTHON_BIN if your environment uses a different path."
  exit 1
fi

if [ ! -f "$VOICE_SCRIPT" ]; then
  echo "VoiceLite script not found: $VOICE_SCRIPT"
  echo "Set VOICELITE_DIR or VOICE_SCRIPT if your script is somewhere else."
  exit 1
fi

echo "Starting VoiceLite"
echo "App dir: $APP_DIR"
echo "Python:  $PYTHON_BIN"
echo "Script:  $VOICE_SCRIPT"
exec "$PYTHON_BIN" "$VOICE_SCRIPT"
