# High-Precision VoiceLite Pipeline

This guide explains how to adapt the VoiceLite pipeline for a stronger computer with a dedicated GPU and roughly 32-48 GB of VRAM.

Baseline VoiceLite is optimized for Raspberry Pi:

```text
USB mic -> faster-whisper tiny/base -> llama.cpp small GGUF -> Piper TTS
```

A high-precision workstation version can trade some power use and model size for much better speech recognition, reasoning, and voice quality:

```text
USB/XLR mic -> faster-whisper large-v3 on CUDA -> llama.cpp larger GGUF on GPU -> higher-quality TTS -> speakers
```

---

## 1. Recommended hardware

Good target machine:

- NVIDIA GPU with 32-48 GB VRAM
- 32-64 GB system RAM minimum
- Fast NVMe storage
- CUDA-capable Linux install, or Windows with working CUDA stack
- Quality USB or XLR microphone
- Good speakers or headphones

A 24 GB GPU can still work well, but 32-48 GB gives much more room for larger LLMs, larger context, and high-precision STT.

---

## 2. High-precision STT

Use a larger Whisper model with GPU acceleration.

Recommended starting point:

```python
WHISPER_MODEL_SIZE = "large-v3"
WHISPER_BEAM_SIZE = 5
```

When loading faster-whisper, prefer CUDA float16:

```python
WhisperModel(
    WHISPER_MODEL_SIZE,
    device="cuda",
    compute_type="float16",
)
```

If VRAM is tight, use:

```python
compute_type="int8_float16"
```

Suggested STT settings for quality:

```python
WHISPER_MODEL_SIZE = "large-v3"
WHISPER_BEAM_SIZE = 5
SAMPLE_RATE = 48000
WHISPER_SAMPLE_RATE = 16000
```

For lower latency while keeping good quality, use:

```python
WHISPER_MODEL_SIZE = "medium.en"   # English only, faster
WHISPER_BEAM_SIZE = 3
```

### STT tradeoffs

- `large-v3` gives the best general transcription quality.
- `medium.en` is often a good real-time sweet spot for English-only use.
- Higher `WHISPER_BEAM_SIZE` improves accuracy but increases latency.
- `beam_size=1` is fastest; `beam_size=5` is higher quality.

---

## 3. Higher-quality LLM

On a 32-48 GB VRAM machine, use a larger instruct model through llama.cpp or another OpenAI-compatible local server.

Good model tiers:

### Fast / conversational

- 7B-9B instruct model
- Q5_K_M, Q6_K, or Q8_0 GGUF
- Very responsive, good for voice

### Better reasoning / richer answers

- 14B-32B instruct model
- Q4_K_M, Q5_K_M, or Q6_K GGUF depending on VRAM
- Better instruction following and less brittle than small Pi-sized models

### High-end local

- 70B class instruct model at Q4, if it fits your VRAM and speed target
- Much better quality, but slower first-token latency
- May be less pleasant for voice unless you tune for short responses

Example llama.cpp server command:

```bash
~/llama.cpp/build/bin/llama-server \
  --host 127.0.0.1 \
  --port 8080 \
  --model ~/models/YOUR-MODEL.gguf \
  --alias local \
  --ctx-size 4096 \
  --n-gpu-layers 999 \
  --threads 8 \
  --threads-batch 8 \
  --batch-size 512 \
  --ubatch-size 128 \
  --parallel 1
```

Notes:

- `--n-gpu-layers 999` offloads as much as possible to GPU.
- Increase `--ctx-size` only if needed; larger context uses more VRAM.
- For voice, first-token latency matters more than giant context.
- Keep `--parallel 1` for a single voice assistant session.

Voice-friendly LLM settings in `voicelite.py`:

```python
LLAMA_MAX_TOKENS = 160
LLAMA_TEMPERATURE = 0.4
MAX_HISTORY_TURNS = 6
```

If the assistant talks too long, lower `LLAMA_MAX_TOKENS` to `96-128`.

---

## 4. Higher-quality TTS options

Piper is fast and simple, but it is not the highest-quality neural TTS available. For a powerful machine, consider these tiers.

### Option A: Piper high-quality voice, simplest

Keep Piper but use a better voice model if available.

Pros:

- Very low latency
- Easy integration
- Stable streaming behavior

Cons:

- Less natural than newer neural TTS systems

### Option B: Kokoro-style local TTS

Use a lightweight neural TTS server with an HTTP API, then replace the Piper subprocess path with HTTP TTS calls.

Pros:

- More natural than Piper
- Often still fast enough for interactive voice

Cons:

- Requires a small TTS server wrapper
- Integration work needed

### Option C: XTTS / StyleTTS2 / other neural TTS

Use a higher-quality neural TTS model for more expressive speech.

Pros:

- More natural and expressive
- Better voice quality

Cons:

- Higher latency
- More GPU/VRAM usage
- Harder to interrupt cleanly unless you chunk carefully

For real-time conversation, prioritize TTS engines that can synthesize short chunks quickly. A beautiful TTS model that takes several seconds per sentence will feel worse than Piper for live interaction.

---

## 5. Keep streaming end-to-end

The most important real-time design rule is: do not wait for the full assistant response before speaking.

VoiceLite should do this:

```text
User finishes speaking
-> STT transcribes
-> LLM starts streaming tokens
-> first sentence/phrase goes to TTS
-> TTS speaks while LLM continues generating
```

Keep this setting conservative:

```python
MAX_TTS_QUEUE_AHEAD_SEC = 1.0 to 1.5
```

Lower values improve interrupt responsiveness. Higher values reduce gaps between spoken chunks.

Suggested high-power setting:

```python
MAX_TTS_QUEUE_AHEAD_SEC = 1.0
```

---

## 6. Microphone/VAD tuning for workstation use

Better STT does not remove the need for good VAD. For a quiet room and quality mic, try:

```python
VAD_THRESHOLD = 0.015
SPEECH_START_FRAMES = 2
SILENCE_END_FRAMES = 28
MIN_SPEECH_SECONDS = 0.30
MIN_VOICED_RATIO = 0.12
ECHO_SUPPRESS_AFTER_TTS_SEC = 0.25
```

For fastest turn-taking:

```python
SILENCE_END_FRAMES = 18 to 28
```

For fewer cutoffs during natural pauses:

```python
SILENCE_END_FRAMES = 34 to 44
```

---

## 7. Suggested high-precision config block

A reasonable first pass for a GPU workstation:

```python
# Mic / STT
SAMPLE_RATE = 48000
WHISPER_SAMPLE_RATE = 16000
WHISPER_MODEL_SIZE = "large-v3"
WHISPER_BEAM_SIZE = 5

# VAD
VAD_FRAME_MS = 20
VAD_THRESHOLD = 0.015
SPEECH_START_FRAMES = 2
SILENCE_END_FRAMES = 28
MIN_SPEECH_SECONDS = 0.30
MIN_VOICED_RATIO = 0.12
ECHO_SUPPRESS_AFTER_TTS_SEC = 0.25

# LLM
LLAMA_HTTP_HOST = "127.0.0.1"
LLAMA_HTTP_PORT = 8080
LLAMA_MODEL = "local"
LLAMA_TEMPERATURE = 0.4
LLAMA_MAX_TOKENS = 160
MAX_HISTORY_TURNS = 6

# Streaming TTS pacing
MAX_TTS_QUEUE_AHEAD_SEC = 1.0
```

And update the Whisper model loader to CUDA:

```python
_model = WhisperModel(
    WHISPER_MODEL_SIZE,
    device="cuda",
    compute_type="float16",
)
```

---

## 8. Latency budget targets

For a smooth voice assistant, aim for:

```text
End-of-speech detection: 300-700 ms
STT transcription:       150-800 ms
LLM first token:         100-700 ms
First TTS audio:         100-700 ms
```

The user experience is mostly determined by time-to-first-spoken-word, not total generation speed.

If it feels slow, tune in this order:

1. Lower `SILENCE_END_FRAMES`.
2. Use a faster STT model or lower `WHISPER_BEAM_SIZE`.
3. Use a smaller/faster LLM quantization.
4. Reduce `LLAMA_MAX_TOKENS`.
5. Use faster TTS or shorter TTS chunks.

---

## 9. Testing checklist

After changes, test each stage independently.

### STT

- Speak a short command.
- Speak a sentence with names/numbers.
- Speak from the normal distance.
- Confirm transcription quality and latency.

### LLM

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Reply in one short sentence."}],"stream":false}'
```

### TTS

- Confirm first word is not clipped.
- Confirm chunks do not run together.
- Confirm barge-in/stop still works.

### Full pipeline

Ask:

- "What can you do?"
- "Tell me a short story."
- "Stop, Alice." during TTS playback.

---

## 10. Recommended approach

Do not upgrade every part at once.

Best sequence:

1. Keep Piper and current LLM; upgrade STT to `large-v3` on CUDA.
2. Upgrade the LLM model and llama.cpp GPU settings.
3. Tune streaming chunk size and `MAX_TTS_QUEUE_AHEAD_SEC`.
4. Only then experiment with higher-quality TTS.

This keeps debugging simple. If speech quality improves but latency gets worse, you will know exactly which stage caused it.
