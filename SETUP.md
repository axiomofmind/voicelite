# VoiceLite Setup

Step-by-step setup for a fresh Raspberry Pi. See `prerequisites.md` for the requirements checklist.

Assumption: you copied the VoiceLite share files into a folder such as `~/VoiceLite`.

## 1. System packages

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y \
  git build-essential cmake \
  libcurl4-openssl-dev curl wget \
  python3-dev python3-venv python3-pip \
  alsa-utils portaudio19-dev \
  libopenblas-dev libatlas-base-dev \
  htop
```

## 2. Configure audio

Plug in your USB microphone and USB speaker. Verify ALSA sees them:

```bash
arecord -l   # microphones
aplay -l     # speakers
```

Test record and playback:

```bash
arecord -d 3 -f S16_LE -r 16000 test.wav && aplay test.wav
```

## 3. Build llama.cpp

```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DLLAMA_CURL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j4
```

Expected binary:

```text
~/llama.cpp/build/bin/llama-server
```

## 4. Download the GGUF model

```bash
python3 -m pip install --user huggingface-hub
mkdir -p ~/models
hf download unsloth/gemma-4-E2B-it-GGUF \
  gemma-4-E2B-it-Q4_K_M.gguf \
  --local-dir ~/models
```

Expected model path:

```text
~/models/gemma-4-E2B-it-Q4_K_M.gguf
```

If you use a different model, update `MODEL_PATH` in `run-llama-gemma4-e2b.sh` or set it as an environment variable.

## 5. Set up Python environment

```bash
python3 -m venv ~/voice-env
source ~/voice-env/bin/activate
pip install --upgrade pip
pip install faster-whisper sounddevice numpy scipy soxr requests
```

The default launcher uses:

```text
~/voice-env/bin/python
```

If you use a different venv, set `VOICELITE_VENV` or `PYTHON_BIN` in `run-voicelite.sh`.

## 6. Install Piper TTS

```bash
mkdir -p ~/piper
cd ~/piper
wget https://github.com/rhasspy/piper/releases/latest/download/piper_linux_aarch64.tar.gz
tar -xzf piper_linux_aarch64.tar.gz
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
```

Expected default paths:

```text
~/piper/piper/piper
~/piper/en_US-amy-medium.onnx
```

Test Piper:

```bash
echo "Hello from Raspberry Pi." | \
  ~/piper/piper/piper \
  --model ~/piper/en_US-amy-medium.onnx \
  --output_raw | \
  aplay -r 22050 -f S16_LE -c 1
```

## 7. Copy VoiceLite files

Copy the share files into one folder, then make launchers executable:

```bash
cd ~/VoiceLite
chmod +x *.sh VoiceLite.desktop
```

## 8. Test llama-server

From the VoiceLite folder:

```bash
./run-llama-gemma4-e2b.sh
```

In another terminal:

```bash
curl http://127.0.0.1:8080/health
```

Expected:

```json
{"status":"ok"}
```

Stop the test server with `Ctrl+C` in the first terminal.

## 9. Run VoiceLite

From the VoiceLite folder:

```bash
./run-voicelite.sh
```

The launcher starts llama-server automatically if `127.0.0.1:8080` is not already healthy, then launches `voicelite.py`.

Stop it with:

```bash
./stop-voicelite.sh
```

## 10. Optional desktop launcher

Edit `VoiceLite.desktop` and change the `Exec=` line to the full path of your desktop wrapper, for example:

```ini
Exec=/home/pi/VoiceLite/start-voicelite-desktop.sh
```

Then copy it to your Desktop:

```bash
cp VoiceLite.desktop ~/Desktop/
chmod +x ~/Desktop/VoiceLite.desktop
gio set ~/Desktop/VoiceLite.desktop metadata::trusted true 2>/dev/null || true
```

## 11. Optional systemd user service

For always-on use, create a user service after manual launching works reliably.

Create `~/.config/systemd/user/voicelite.service`:

```ini
[Unit]
Description=VoiceLite Voice Assistant
After=network.target

[Service]
WorkingDirectory=%h/VoiceLite
ExecStart=%h/VoiceLite/run-voicelite.sh
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
```

Enable and start:

```bash
sudo loginctl enable-linger $USER
systemctl --user daemon-reload
systemctl --user enable voicelite.service
systemctl --user start voicelite.service
```

Check logs:

```bash
systemctl --user status voicelite.service
journalctl --user -u voicelite.service -f
```

## Troubleshooting

- If the mic or speaker is not detected, run `arecord -l` and `aplay -l`.
- If llama-server is slow, use a smaller GGUF model, lower context size, or improve cooling.
- If speech detection is too sensitive or not sensitive enough, see `mictuning.md`.
- If Piper clips the first word, increase the TTS startup/prime timing values in `voicelite.py`.
- With `VERBOSE = True`, transcripts and assistant responses print to the terminal.
