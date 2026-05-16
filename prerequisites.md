# VoiceLite Prerequisites

Requirements checklist before running VoiceLite.

---

## 1. Raspberry Pi hardware

- Raspberry Pi capable of local inference — Pi 5 recommended.
- RAM for the chosen GGUF model:
  - 1.5B–4B Q4 models are the practical starting point (4GB RAM minimum).
  - 7B–9B Q4 models may work but will be slower and need more RAM.
- Fast storage — SSD preferred; model loading from SD card is slow.
- Reliable power supply; local inference pushes CPU load hard.

---

## 2. Audio hardware

- USB microphone detected by ALSA/sounddevice.
- USB speaker/DAC or other ALSA playback device.

Verify:

```bash
arecord -l   # should show your mic
aplay -l     # should show your speaker
```

VoiceLite defaults:

- Mic hint: `USB` (auto-selects first USB input device)
- Playback hint: `USB` (auto-selects first USB output device)
- Piper sample rate: 22050 Hz

---

## 3. System packages

```bash
sudo apt update
sudo apt install -y git cmake build-essential libcurl4-openssl-dev curl wget
sudo apt install -y python3-dev python3-venv python3-pip portaudio19-dev
sudo apt install -y alsa-utils htop
```

---

## 4. Python environment

Create a virtual environment and install dependencies:

```bash
python3 -m venv ~/voice-env
source ~/voice-env/bin/activate
pip install faster-whisper sounddevice numpy scipy soxr requests
```

---

## 5. llama.cpp / llama-server

Clone and build with CURL support:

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

Verify:

```bash
~/llama.cpp/build/bin/llama-server --help
```

---

## 6. GGUF model

A llama.cpp-compatible GGUF instruct/chat model. Default:

```bash
mkdir -p ~/models
hf download unsloth/gemma-4-E2B-it-GGUF \
  gemma-4-E2B-it-Q4_K_M.gguf \
  --local-dir ~/models
```

Start with a 2B–4B Q4 model. Avoid large context sizes on the Pi — `--ctx-size 1024` is a good starting point.

---

## 7. Piper TTS

```bash
mkdir -p ~/piper && cd ~/piper
wget https://github.com/rhasspy/piper/releases/latest/download/piper_linux_aarch64.tar.gz
tar -xzf piper_linux_aarch64.tar.gz
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
```

Expected paths (used by default in `voicelite.py`):

```text
~/piper/piper/piper
~/piper/en_US-amy-medium.onnx
```

Test:

```bash
echo "Test." | ~/piper/piper/piper \
  --model ~/piper/en_US-amy-medium.onnx \
  --output_raw | aplay -r 22050 -f S16_LE -c 1
```

---

## 8. llama-server health check

After starting `run-llama-gemma4-e2b.sh`, verify:

```bash
curl http://127.0.0.1:8080/health
# Expected: {"status":"ok"}
```

Full API test:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Reply with exactly: ready"}],"stream":false}'
```

---

## 9. Pi CPU overclocking

VoiceLite benefits from higher sustained CPU speed, especially during local llama.cpp inference. Overclocking is optional, but it can make turn-taking feel noticeably smoother.

A heatsink or active cooler is strongly recommended. Watch temperatures and throttling; if the Pi becomes unstable, reduce or remove the overclock.

Edit the Pi boot config:

```bash
sudo cp /boot/firmware/config.txt /boot/firmware/config.txt.bak
sudo nano /boot/firmware/config.txt
```

On older Raspberry Pi OS installs, the file may be:

```bash
sudo cp /boot/config.txt /boot/config.txt.bak
sudo nano /boot/config.txt
```

Add this near the end of the file for a modest Raspberry Pi 5 overclock:

```ini
[pi5]
arm_freq=2800
over_voltage_delta=50000
```

Then reboot:

```bash
sudo reboot
```

After reboot, verify clock, temperature, and throttling:

```bash
vcgencmd measure_clock arm
vcgencmd measure_temp
vcgencmd get_throttled
```

`get_throttled` should ideally report `0x0`. If you see throttling, improve cooling or lower `arm_freq`.

---

## 10. Network

VoiceLite does not require internet access at runtime. Network is only needed during setup to:

- install packages
- clone and build dependencies
- download GGUF models

All runtime communication is local:

```text
127.0.0.1:8080
```
