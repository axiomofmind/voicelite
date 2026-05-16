#!/usr/bin/env bash
set -euo pipefail

# Share-friendly desktop wrapper.
# If this script lives beside the run script, no path edits are needed.
APP_DIR="${VOICELITE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
VOICE_SCRIPT="${VOICE_SCRIPT:-$APP_DIR/voicelite.py}"
RUN_SCRIPT="${RUN_SCRIPT:-$APP_DIR/run-voicelite.sh}"
VOICE_SERVICE="${VOICE_SERVICE:-voice5.service}"

cd "$APP_DIR"

echo "VoiceLite launcher"
echo "====================================="
echo

if pgrep -af "$VOICE_SCRIPT" >/dev/null 2>&1; then
  echo "VoiceLite is already running:"
  pgrep -af "$VOICE_SCRIPT" || true
  echo
  echo "To stop it, close the running terminal or kill this process: $VOICE_SCRIPT"
  echo
  read -r -p "Press Enter to close... " _
  exit 0
fi

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet "$VOICE_SERVICE"; then
  echo "$VOICE_SERVICE is active and may own the microphone/speaker."
  echo "Stopping $VOICE_SERVICE first..."
  systemctl --user stop "$VOICE_SERVICE" || true
fi

if [ ! -x "$RUN_SCRIPT" ]; then
  echo "Run script not found or not executable: $RUN_SCRIPT"
  read -r -p "Press Enter to close... " _
  exit 1
fi

echo "Starting VoiceLite. Leave this terminal open while using it."
echo "App dir: $APP_DIR"
echo

exec "$RUN_SCRIPT"
