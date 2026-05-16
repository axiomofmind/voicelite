# VoiceLite

VoiceLite is a local Raspberry Pi voice assistant pipeline:

```text
USB mic → faster-whisper STT → llama.cpp / Gemma 4 E2B → Piper TTS → speaker
```

It is designed for local/offline runtime after setup. The default configuration expects a Raspberry Pi 5, USB mic/speaker, llama.cpp, a Gemma 4 E2B GGUF model, and Piper.

## Files

- `voicelite.py` — main assistant script.
- `run-voicelite.sh` — starts llama-server if needed, then starts VoiceLite.
- `run-llama-gemma4-e2b.sh` — generic llama.cpp server launcher.
- `start-voicelite-desktop.sh` — wrapper for desktop launching.
- `VoiceLite.desktop` — optional clickable desktop launcher; edit its `Exec=` path after copying.
- `stop-voicelite.sh` — stops VoiceLite and the matching llama-server process.
- `SETUP.md` — full setup steps.
- `prerequisites.md` — requirements checklist.
- `mictuning.md` — quick microphone/VAD tuning guide.

## Quick start after setup

From the folder containing these files:

```bash
chmod +x *.sh VoiceLite.desktop
./run-voicelite.sh
```

Stop it with:

```bash
./stop-voicelite.sh
```

## Common paths to adjust

Most paths auto-detect or use `$HOME`. If your setup differs, edit the top of these files or set environment variables:

- Python venv: `VOICELITE_VENV` or `PYTHON_BIN`
- VoiceLite folder: `VOICELITE_DIR`
- llama-server binary: `LLAMA_SERVER`
- GGUF model path: `MODEL_PATH`
- llama-server start script: `LLAMA_START_SCRIPT`

For the desktop launcher, edit only this line in `VoiceLite.desktop` if needed:

```ini
Exec=/path/to/start-voicelite-desktop.sh
```
