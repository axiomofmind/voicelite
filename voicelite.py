#!/usr/bin/env python3
"""
voicelite.py — local voice front-end + llama-server chat layer.

What stays local (fast on Pi):
  - Continuous VAD listening
  - Interruption/barge-in capture during TTS
  - Piper TTS output

What moves to local llama-server:
  - Lightweight local chat via llama-server /v1/chat/completions

Assumes local llama-server is running, or run-voicelite.sh starts it.
"""

import os
os.environ["ONNXRUNTIME_LOG_SEVERITY_LEVEL"] = "3"

import json
import re
import time
import threading
import subprocess
import http.client
from collections import deque
from difflib import SequenceMatcher

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

try:
    import soxr
    HAVE_SOXR = True
except Exception:
    HAVE_SOXR = False
    from scipy.signal import resample_poly

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
VERBOSE = True  # True = print debug logs

# Mic input: set index explicitly (e.g. 2) or None for auto-pick by hint.
MIC_DEVICE_INDEX = None
MIC_DEVICE_HINT = "USB"  # matched against input device name
MIC_STARTUP_WAIT_SEC = 16.0  # wait for USB mic enumeration after reboot/login
MIC_RETRY_INTERVAL_SEC = 0.45  # mic re-probe interval
SAMPLE_RATE = 48000  # mic capture rate; 16000 is lighter if your mic supports it
WHISPER_SAMPLE_RATE = 16000  # Whisper expects 16 kHz input

# VAD (input) — tuned less sensitive to room/speaker bleed
VAD_FRAME_MS = 20  # frame size in ms (10/20/30 are common)
VAD_THRESHOLD = 0.020  # higher = less sensitive to quiet speech
SPEECH_START_FRAMES = 3  # voiced frames needed to start recording
SILENCE_END_FRAMES = 44  # silent frames before ending an utterance (lower = faster turn-taking)
PRE_BUFFER_FRAMES = 60  # keep this much audio before speech start
MIN_SPEECH_SECONDS = 0.4  # ignore clips shorter than this
MAX_SPEECH_SECONDS = 20  # hard cap per utterance
MIN_VOICED_RATIO = 0.18  # drop clips that are mostly silence/noise after trigger

# Interrupt / barge-in — phrase-gated to avoid self-echo cutoffs
INTERRUPT_THRESHOLD_BASE = 0.028  # raise for fewer accidental capture attempts
INTERRUPT_START_FRAMES = 6  # voiced frames needed to start interrupt capture
INTERRUPT_NOISE_MULT = 1.8  # raise in noisy rooms; lowers sensitivity
INTERRUPT_NOISE_ALPHA = 0.05  # EMA speed for ambient noise tracking
INTERRUPT_THRESHOLD_MAX = 0.060  # cap for dynamic threshold
INTERRUPT_TRIGGER_MULT = 0.90  # substantially lower trigger threshold for interrupt-capture testing
INTERRUPT_PRE_BUFFER_FRAMES = 10  # small pre-roll keeps phrase start while limiting old TTS bleed
INTERRUPT_MIN_CAPTURE_SECONDS = 0.30  # phrase check can run on short clips
INTERRUPT_MAX_CAPTURE_SECONDS = 0.95  # cap phrase windows so interrupt decisions return faster
INTERRUPT_SILENCE_END_FRAMES = 8  # faster end-of-phrase detect during barge-in capture
INTERRUPT_SILENCE_THRESHOLD = 0.022  # slightly stricter than general VAD during interrupt capture
INTERRUPT_MAX_ATTEMPTS = 2  # max failed interrupt checks before a temporary backoff
INTERRUPT_RETRY_COOLDOWN_SEC = 0.75  # avoid repeated false interrupt attempts that cause choppy audio
INTERRUPT_BURST_BACKOFF_SEC = 1.3  # longer cooldown after repeated failed interrupt checks
INTERRUPT_ARM_DELAY_SEC = 0.22  # guard to avoid first-word startup duck/chop
INTERRUPT_PHRASE_MATCH_RATIO = 0.72  # fuzzy match threshold for stop command recognition
INTERRUPT_DUCK_ON_DETECT = False  # VoiceLite: avoid dropping Piper audio during false barge-in checks
INTERRUPT_DUCK_HOLD_SEC = 0.16  # short duck window; long windows can sound choppy
INTERRUPT_STOP_PHRASES = {
    "hey alice stop",
    "alice stop",
    "stop alice",
    "alice be quiet",
}
INTERRUPT_ALLOW_BARE_STOP = False  # if True, "stop" alone can interrupt

# STT — speed-focused defaults (raise if you want more accuracy)
WHISPER_MODEL_SIZE = "tiny.en"  # tiny.en = fastest, base.en = more accurate
WHISPER_BEAM_SIZE = 1  # beam size 1-5; 1 is fastest/least accurate
HALLUCINATION_PHRASES = {"ok", "okay"}
HALLUCINATION_REPEAT_WINDOW_SEC = 12

# Local llama-server bridge (VoiceLite)
LLAMA_HTTP_HOST = "127.0.0.1"
LLAMA_HTTP_PORT = 8080
LLAMA_HTTP_ENDPOINT = "/v1/chat/completions"
LLAMA_MODEL = "local"  # alias configured in run-llama-gemma4-e2b.sh
LLAMA_TIMEOUT_SEC = 180
LLAMA_TEMPERATURE = 0.4
LLAMA_MAX_TOKENS = 128
MAX_HISTORY_TURNS = 4

VOICE_SYSTEM_PROMPT = """
You are Alice, a warm, concise voice assistant running locally on a Raspberry Pi.
Speak naturally in 1-3 short sentences unless the user asks for detail.
Prefer plain spoken language; avoid markdown, tables, code blocks, URLs, and long lists.
You do not have OpenClaw tools, workspace context, memory, web access, or external actions in this lite mode.
If a request needs those abilities, say briefly that this local voice mode cannot do that.
Do not include hidden reasoning, thinking tags, XML tags, or analysis in your reply.
""".strip()

chat_history = []

# TTS
TTS_MAX_CHARS = 2600  # max chars spoken per assistant turn (long-story friendly)
PIPER_BIN = os.path.expanduser("~/piper/piper/piper")  # Piper binary path
PIPER_MODEL = os.path.expanduser("~/piper/en_US-amy-medium.onnx")  # voice model file
PIPER_SAMPLE_RATE = 22050  # Piper output sample rate
# Use "auto" to pick USB card dynamically after reboot (falls back to ALSA default if not found)
APLAY_DEVICE = "auto"
APLAY_DEVICE_HINT = "USB"  # card-name hint used by auto mode
TTS_WARMUP_SEC = 0.40  # initial silence to avoid clipped starts
TTS_FIRST_CHUNK_PRIME_SEC = 0.12  # extra startup silence before first spoken chunk
TTS_FIRST_CHUNK_SETTLE_SEC = 0.07  # delay to reduce first-word clipping on powered speakers/USB DACs
TTS_INTER_CHUNK_PRIME_SEC = 0.012  # tiny gap before follow-up chunks to avoid clipped initials
TTS_DRAIN_MAX_WAIT_SEC = 4.0  # max extra wait for playback to fully drain before main listen resumes
ECHO_SUPPRESS_AFTER_TTS_SEC = 0.35  # short post-TTS mic guard to avoid speaker-tail self-capture
MAX_TTS_QUEUE_AHEAD_SEC = 1.25  # backpressure so streamed TTS stays interruptible

# Visual/audio-drain tracking
# No RGB matrix in this build. Keep a tiny playback-tail estimate so TTS drain
# and barge-in timing still work without FFT/rendering overhead.
MATRIX_AUDIO_TAIL_PAD_SEC = 0.20

# Shared state
# ──────────────────────────────────────────────────────────────────────────────
interrupted = threading.Event()
mic_released = threading.Event()
mic_released.set()
interrupt_audio = []
recent_spoken_norm = deque(maxlen=6)

tts_processes = []
tts_lock = threading.Lock()

_cached_mic_device_index = None
_cached_mic_device_name = None
_recent_short_transcripts = deque(maxlen=8)
_last_tts_end_monotonic = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def log(msg=""):
    if VERBOSE:
        print(msg, flush=True)


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio ** 2)))


def resample_to_16k(audio: np.ndarray) -> np.ndarray:
    if SAMPLE_RATE == WHISPER_SAMPLE_RATE:
        return np.asarray(audio, dtype=np.float32)
    if HAVE_SOXR:
        out = soxr.resample(audio, SAMPLE_RATE, WHISPER_SAMPLE_RATE, quality="MQ")
        return np.asarray(out, dtype=np.float32)
    out = resample_poly(audio, up=1, down=SAMPLE_RATE // WHISPER_SAMPLE_RATE)
    return np.asarray(out, dtype=np.float32)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def looks_like_echo(query: str) -> bool:
    qn = normalize_text(query)
    if len(qn) < 12:
        return False

    q_tokens = set(qn.split())
    for spoken in recent_spoken_norm:
        if qn in spoken or spoken in qn:
            return True

        ratio = SequenceMatcher(None, qn, spoken).ratio()
        if ratio >= 0.64:
            return True

        s_tokens = set(spoken.split())
        if q_tokens and s_tokens:
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            if overlap >= 0.72:
                return True

    return False


def looks_like_stt_hallucination(query: str, max_no_speech_prob: float | None) -> bool:
    qn = normalize_text(query)
    if not qn:
        return True

    now = time.monotonic()
    _recent_short_transcripts.append((now, qn))

    if max_no_speech_prob is not None and max_no_speech_prob >= 0.70 and len(qn.split()) <= 3:
        return True

    if qn in HALLUCINATION_PHRASES:
        repeats = sum(
            1
            for ts, txt in _recent_short_transcripts
            if txt == qn and (now - ts) <= HALLUCINATION_REPEAT_WINDOW_SEC
        )
        if repeats >= 3:
            return True

    return False


def is_interrupt_stop_command(text: str) -> bool:
    qn = normalize_text(text)
    if not qn:
        return False

    words = qn.split()
    tokens = set(words)

    if INTERRUPT_ALLOW_BARE_STOP and "stop" in tokens:
        return True

    # Focus on the tail (most recent speech) so earlier speaker bleed doesn't hide commands.
    tails = {qn}
    for k in (3, 4, 5, 6):
        if len(words) >= k:
            tails.add(" ".join(words[-k:]))

    for candidate in tails:
        for phrase in INTERRUPT_STOP_PHRASES:
            if phrase in candidate:
                return True
            if SequenceMatcher(None, candidate, phrase).ratio() >= INTERRUPT_PHRASE_MATCH_RATIO:
                return True

    # Token-based fallback for common name variants.
    name_variants = {"alice", "alyce", "alise", "alicia", "ellis", "alyx"}
    if "stop" in tokens and any(name in tokens for name in name_variants):
        return True

    # In interrupt mode, STT often truncates to a single decisive token.
    if "stop" in tokens and len(tokens) <= 4:
        return True

    return False


def resolve_mic_device_index(force_refresh: bool = False):
    """Resolve input device index robustly across USB device reordering.

    Priority:
      1) Explicit MIC_DEVICE_INDEX (if set)
      2) First input device whose name matches MIC_DEVICE_HINT
      3) First input device with 'usb' in name
      4) None (sounddevice default input)
    """
    global _cached_mic_device_index, _cached_mic_device_name

    if MIC_DEVICE_INDEX is not None:
        return MIC_DEVICE_INDEX

    if not force_refresh and _cached_mic_device_index is not None:
        # Validate cached index still exists and is an input device.
        try:
            devices = sd.query_devices()
            idx = int(_cached_mic_device_index)
            if 0 <= idx < len(devices):
                dev = devices[idx]
                if int(dev.get("max_input_channels", 0)) > 0:
                    return idx
        except Exception:
            pass
        _cached_mic_device_index = None

    hint = (MIC_DEVICE_HINT or "").strip().lower()

    try:
        devices = sd.query_devices()

        if hint:
            for idx, dev in enumerate(devices):
                max_in = int(dev.get("max_input_channels", 0))
                name = str(dev.get("name", ""))
                if max_in > 0 and hint in name.lower():
                    _cached_mic_device_index = idx
                    _cached_mic_device_name = name
                    log(f"Mic input device: {idx} ({name})")
                    return idx

        for idx, dev in enumerate(devices):
            max_in = int(dev.get("max_input_channels", 0))
            name = str(dev.get("name", ""))
            if max_in > 0 and "usb" in name.lower():
                _cached_mic_device_index = idx
                _cached_mic_device_name = name
                log(f"Mic input device: {idx} ({name})")
                return idx
    except Exception:
        pass

    _cached_mic_device_index = None
    _cached_mic_device_name = "sounddevice default"
    log("Mic input device: sounddevice default")
    return None


def wait_for_mic_ready(timeout_sec: float = MIC_STARTUP_WAIT_SEC) -> bool:
    """Best-effort wait for a usable capture stream after reboot/hotplug."""
    deadline = time.monotonic() + max(0.0, timeout_sec)
    frame_samples = int(SAMPLE_RATE * VAD_FRAME_MS / 1000)

    while time.monotonic() < deadline:
        mic_device = resolve_mic_device_index(force_refresh=True)
        stream = None
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=mic_device,
                blocksize=frame_samples,
            )
            stream.start()
            stream.stop()
            stream.close()
            log(f"Mic ready: {mic_device} ({_cached_mic_device_name})")
            return True
        except Exception:
            if stream:
                try:
                    stream.close()
                except Exception:
                    pass
            time.sleep(MIC_RETRY_INTERVAL_SEC)

    log("Mic not ready yet; continuing with runtime retries")
    return False


def resolve_aplay_device() -> str | None:
    """Resolve ALSA playback device robustly across card-id reordering.

    Returns e.g. 'plughw:0,0' or None (use ALSA default).
    """
    if not APLAY_DEVICE or APLAY_DEVICE.lower() == "default":
        return None

    if APLAY_DEVICE.lower() != "auto":
        return APLAY_DEVICE

    # Prefer a USB card by hint from /proc/asound/cards
    try:
        with open("/proc/asound/cards", "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        for ln in lines:
            m = re.match(r"\s*(\d+)\s*\[", ln)
            if not m:
                continue
            card = m.group(1)
            if APLAY_DEVICE_HINT.lower() in ln.lower() or "usb" in ln.lower():
                return f"plughw:{card},0"
    except Exception:
        pass

    # Fallback: let ALSA pick default output
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Init STT (lazy-load for faster startup)
# ──────────────────────────────────────────────────────────────────────────────
whisper_model = None
_whisper_model_lock = threading.Lock()


def get_whisper_model():
    global whisper_model
    if whisper_model is not None:
        return whisper_model

    with _whisper_model_lock:
        if whisper_model is None:
            whisper_model = WhisperModel(
                WHISPER_MODEL_SIZE,
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
            )
    return whisper_model


# ──────────────────────────────────────────────────────────────────────────────
# No-op visual state / lightweight playback drain tracker
class AudioPlaybackState:
    """Lightweight playback state tracker.

    It intentionally does no drawing, no FFT, and no worker thread. The only
    thing it preserves is an estimate of queued audio duration, because the TTS
    loop uses that to keep the interrupt listener alive until playback drains.
    """

    def __init__(self):
        self.audio_play_until = 0.0

    def start(self):
        pass

    def stop(self):
        self.audio_play_until = 0.0

    def speech_start(self):
        self.audio_play_until = max(self.audio_play_until, time.monotonic())

    def speech_end(self):
        pass

    def interrupt_stop(self):
        self.audio_play_until = 0.0

    def startup_wait_start(self):
        pass

    def startup_wait_stop(self):
        pass

    def listening_start(self):
        pass

    def thinking_start(self):
        pass

    def idle(self):
        pass

    def push_pcm16le(self, raw: bytes):
        if not raw:
            return
        now = time.monotonic()
        seconds = len(raw) / float(2 * PIPER_SAMPLE_RATE)
        self.audio_play_until = max(self.audio_play_until, now) + seconds


matrix_eq = AudioPlaybackState()


# Persistent TTS engine
# ──────────────────────────────────────────────────────────────────────────────
class PersistentTTS:
    def __init__(self):
        self.aplay = None
        self.piper = None
        self.pump_thread = None
        self.stop_evt = threading.Event()
        self.started = False
        self.first_chunk = True
        self.output_paused = False
        self.pause_until = 0.0

    def _alive(self, p):
        return p is not None and p.poll() is None

    def pause_output(self, hold_sec: float = INTERRUPT_DUCK_HOLD_SEC):
        # Soft duck: mute writes briefly instead of SIGSTOP on aplay.
        # This avoids ALSA/xfer stalls that caused choppy or delayed starts.
        now = time.monotonic()
        self.output_paused = True
        self.pause_until = max(getattr(self, "pause_until", 0.0), now + max(0.0, hold_sec))
        return True

    def resume_output(self):
        self.pause_until = 0.0
        self.output_paused = False

    def _pump_audio(self):
        try:
            while not self.stop_evt.is_set() and self._alive(self.piper) and self._alive(self.aplay):
                chunk = self.piper.stdout.read(4096)
                if not chunk:
                    break
                try:
                    if time.monotonic() < getattr(self, "pause_until", 0.0):
                        muted = b"\x00" * len(chunk)
                        self.aplay.stdin.write(muted)
                        matrix_eq.push_pcm16le(muted)
                    else:
                        self.output_paused = False
                        self.aplay.stdin.write(chunk)
                        matrix_eq.push_pcm16le(chunk)
                except Exception:
                    break
        except Exception:
            pass

    def start(self):
        if self.started and self._alive(self.piper) and self._alive(self.aplay):
            return

        self.stop()

        aplay_cmd = [
            "aplay", "-r", str(PIPER_SAMPLE_RATE), "-f", "S16_LE", "-t", "raw", "-q",
            "--buffer-time=120000", "--period-time=30000",
        ]
        device = resolve_aplay_device()
        if device:
            aplay_cmd += ["-D", device]
        log(f"TTS output device: {device or 'ALSA default'}")

        self.aplay = subprocess.Popen(aplay_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.piper = subprocess.Popen(
            [PIPER_BIN, "--model", PIPER_MODEL, "--output_raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.output_paused = False
        self.pause_until = 0.0

        with tts_lock:
            tts_processes[:] = [p for p in tts_processes if p.poll() is None]
            tts_processes.extend([self.aplay, self.piper])

        try:
            self.aplay.stdin.write(b"\x00" * int(PIPER_SAMPLE_RATE * TTS_WARMUP_SEC) * 2)
        except Exception:
            pass

        self.stop_evt.clear()
        self.pump_thread = threading.Thread(target=self._pump_audio, daemon=True)
        self.pump_thread.start()
        self.started = True
        matrix_eq.start()

    def begin_response(self):
        self.start()
        self.first_chunk = True

    def speak(self, text: str) -> bool:
        if not text or interrupted.is_set():
            return False

        self.start()

        try:
            if self.first_chunk:
                try:
                    self.aplay.stdin.write(b"\x00" * int(PIPER_SAMPLE_RATE * TTS_FIRST_CHUNK_PRIME_SEC) * 2)
                    self.aplay.stdin.flush()
                except Exception:
                    pass
                time.sleep(TTS_FIRST_CHUNK_SETTLE_SEC)
                matrix_eq.speech_start()
                payload = "  " + text + "\n"
                self.first_chunk = False
            else:
                matrix_eq.speech_start()
                try:
                    self.aplay.stdin.write(b"\x00" * int(PIPER_SAMPLE_RATE * TTS_INTER_CHUNK_PRIME_SEC) * 2)
                    self.aplay.stdin.flush()
                except Exception:
                    pass
                payload = " " + text + "\n"

            self.piper.stdin.write(payload.encode("utf-8"))
            self.piper.stdin.flush()
            return True
        except Exception:
            self.stop()
            return False

    def stop(self):
        self.stop_evt.set()
        matrix_eq.speech_end()
        self.resume_output()

        piper = self.piper
        aplay = self.aplay

        if piper:
            try:
                if piper.stdin:
                    piper.stdin.close()
            except Exception:
                pass
            try:
                if piper.stdout:
                    piper.stdout.close()
            except Exception:
                pass

        if aplay:
            try:
                if aplay.stdin:
                    aplay.stdin.close()
            except Exception:
                pass

        if self.pump_thread:
            self.pump_thread.join(timeout=1.0)

        for p in [piper, aplay]:
            if p:
                try:
                    p.wait(timeout=0.6)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass

        with tts_lock:
            for p in [aplay, piper]:
                if p in tts_processes:
                    tts_processes.remove(p)

        self.aplay = None
        self.piper = None
        self.pump_thread = None
        self.started = False
        self.output_paused = False
        self.pause_until = 0.0


tts_engine = PersistentTTS()


def hard_stop_tts_immediate():
    with tts_lock:
        for p in list(tts_processes):
            try:
                p.kill()
            except Exception:
                pass
        tts_processes.clear()
    tts_engine.stop()
    matrix_eq.interrupt_stop()


# ──────────────────────────────────────────────────────────────────────────────
# Listening
# ──────────────────────────────────────────────────────────────────────────────
def listen_for_utterance(on_speech_start=None) -> np.ndarray:
    global _last_tts_end_monotonic

    frame_samples = int(SAMPLE_RATE * VAD_FRAME_MS / 1000)

    mic_released.wait(timeout=10)

    # Brief guard after TTS to avoid re-capturing speaker tail/room reflections.
    guard_for = (_last_tts_end_monotonic + max(0.0, ECHO_SUPPRESS_AFTER_TTS_SEC)) - time.monotonic()
    if guard_for > 0:
        time.sleep(min(0.8, guard_for))

    time.sleep(0.08)

    stream_ctx = None
    for attempt in range(5):
        mic_device = resolve_mic_device_index(force_refresh=(attempt > 0))
        try:
            stream_ctx = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=mic_device,
                blocksize=frame_samples,
            )
            stream_ctx.start()
            break
        except Exception:
            if stream_ctx:
                try:
                    stream_ctx.close()
                except Exception:
                    pass
            stream_ctx = None
            time.sleep(0.35)

    if stream_ctx is None:
        log("✗ Could not open mic")
        return np.array([], dtype=np.float32)

    speech_frames = 0
    silence_frames = 0
    is_speaking = False
    audio_buffer = []
    pre_buffer = deque(maxlen=PRE_BUFFER_FRAMES)
    max_frames = int(MAX_SPEECH_SECONDS * 1000 / VAD_FRAME_MS)
    total_frames = 0
    voiced_frames = 0

    try:
        while True:
            frame, _ = stream_ctx.read(frame_samples)
            frame = frame.flatten()
            energy = rms(frame)

            if not is_speaking:
                pre_buffer.append(frame)
                if energy > VAD_THRESHOLD:
                    speech_frames += 1
                    if speech_frames >= SPEECH_START_FRAMES:
                        is_speaking = True
                        silence_frames = 0
                        audio_buffer.extend(pre_buffer)
                        pre_buffer.clear()
                        if callable(on_speech_start):
                            try:
                                on_speech_start()
                            except Exception:
                                pass
                else:
                    speech_frames = 0
            else:
                audio_buffer.append(frame)
                total_frames += 1

                if energy < VAD_THRESHOLD:
                    silence_frames += 1
                    if silence_frames >= SILENCE_END_FRAMES:
                        break
                else:
                    voiced_frames += 1
                    silence_frames = 0

                if total_frames >= max_frames:
                    break
    finally:
        try:
            stream_ctx.stop()
            stream_ctx.close()
        except Exception:
            pass

    if not audio_buffer:
        return np.array([], dtype=np.float32)

    audio = np.concatenate(audio_buffer)
    if len(audio) / SAMPLE_RATE < MIN_SPEECH_SECONDS:
        return np.array([], dtype=np.float32)

    if total_frames > 0:
        voiced_ratio = voiced_frames / total_frames
        if voiced_ratio < MIN_VOICED_RATIO:
            return np.array([], dtype=np.float32)

    return audio


def check_for_interrupt():
    frame_samples = int(SAMPLE_RATE * VAD_FRAME_MS / 1000)
    speech_frames = 0
    silence_frames = 0
    capturing = False
    audio_buffer = []
    pre_buffer = deque(maxlen=INTERRUPT_PRE_BUFFER_FRAMES)
    max_capture = int(INTERRUPT_MAX_CAPTURE_SECONDS * 1000 / VAD_FRAME_MS)
    capture_frames = 0
    attempts = 0

    mic_released.clear()
    noise_ema = INTERRUPT_THRESHOLD_BASE
    ducked = False
    duck_deadline = 0.0
    next_trigger_at = 0.0
    arm_at = time.monotonic() + max(0.0, INTERRUPT_ARM_DELAY_SEC)

    try:
        mic_device = resolve_mic_device_index()
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=mic_device,
            blocksize=frame_samples,
        ) as stream:
            while not interrupted.is_set():
                now = time.monotonic()
                if ducked and now >= duck_deadline:
                    tts_engine.resume_output()
                    ducked = False

                frame, _ = stream.read(frame_samples)
                frame = frame.flatten()
                energy = rms(frame)

                if not capturing:
                    noise_ema = (1.0 - INTERRUPT_NOISE_ALPHA) * noise_ema + INTERRUPT_NOISE_ALPHA * energy
                    dynamic_threshold = max(
                        INTERRUPT_THRESHOLD_BASE,
                        min(INTERRUPT_THRESHOLD_MAX, noise_ema * INTERRUPT_NOISE_MULT),
                    )
                    trigger_threshold = min(INTERRUPT_THRESHOLD_MAX, dynamic_threshold * INTERRUPT_TRIGGER_MULT)

                    pre_buffer.append(frame)

                    if now < next_trigger_at:
                        speech_frames = 0
                        continue

                    if energy > trigger_threshold:
                        speech_frames += 1
                        if speech_frames >= INTERRUPT_START_FRAMES:
                            capturing = True
                            silence_frames = 0
                            capture_frames = 0
                            audio_buffer = list(pre_buffer)
                            pre_buffer.clear()

                            if INTERRUPT_DUCK_ON_DETECT and now >= arm_at:
                                tts_engine.pause_output(INTERRUPT_DUCK_HOLD_SEC)
                                ducked = tts_engine.output_paused
                                if ducked:
                                    duck_deadline = time.monotonic() + max(0.0, INTERRUPT_DUCK_HOLD_SEC)
                    else:
                        speech_frames = 0
                else:
                    audio_buffer.append(frame)
                    capture_frames += 1

                    if energy < INTERRUPT_SILENCE_THRESHOLD:
                        silence_frames += 1
                    else:
                        silence_frames = 0

                    done = silence_frames >= INTERRUPT_SILENCE_END_FRAMES or capture_frames >= max_capture
                    if done:
                        if ducked:
                            tts_engine.resume_output()
                            ducked = False

                        if audio_buffer:
                            audio = np.concatenate(audio_buffer)
                            duration = len(audio) / SAMPLE_RATE
                            if duration >= INTERRUPT_MIN_CAPTURE_SECONDS:
                                attempts += 1
                                try:
                                    phrase = speech_to_text_interrupt(audio)
                                except Exception:
                                    phrase = ""

                                if phrase:
                                    log(f"Interrupt candidate: {phrase}")

                                if is_interrupt_stop_command(phrase):
                                    log("Interrupt stop command accepted")
                                    interrupted.set()
                                    hard_stop_tts_immediate()
                                    break

                                if attempts >= max(1, INTERRUPT_MAX_ATTEMPTS):
                                    # Too many failed checks in a burst: back off longer,
                                    # then re-arm interrupt detection.
                                    attempts = 0
                                    next_trigger_at = time.monotonic() + max(
                                        0.0,
                                        max(INTERRUPT_RETRY_COOLDOWN_SEC, INTERRUPT_BURST_BACKOFF_SEC),
                                    )
                                else:
                                    next_trigger_at = time.monotonic() + max(0.0, INTERRUPT_RETRY_COOLDOWN_SEC)

                        # No accepted stop command: reset capture and keep listening.
                        if next_trigger_at < time.monotonic():
                            next_trigger_at = time.monotonic() + max(0.0, INTERRUPT_RETRY_COOLDOWN_SEC)
                        capturing = False
                        speech_frames = 0
                        silence_frames = 0
                        capture_frames = 0
                        audio_buffer = []

    except Exception:
        pass
    finally:
        tts_engine.resume_output()
        mic_released.set()


# ──────────────────────────────────────────────────────────────────────────────
# STT and text cleanup
# ──────────────────────────────────────────────────────────────────────────────
def speech_to_text(audio: np.ndarray, suppress_hallucinations: bool = True) -> str:
    if audio.size == 0:
        return ""

    audio_16k = resample_to_16k(audio)

    segments, _ = get_whisper_model().transcribe(
        audio_16k,
        beam_size=WHISPER_BEAM_SIZE,
        best_of=1,
        language="en",
        vad_filter=True,
        condition_on_previous_text=False,
        temperature=0.0,
    )

    texts = []
    max_no_speech_prob = None
    for seg in segments:
        t = (seg.text or "").strip()
        if t:
            texts.append(t)
        nsp = getattr(seg, "no_speech_prob", None)
        if isinstance(nsp, (int, float)):
            max_no_speech_prob = nsp if max_no_speech_prob is None else max(max_no_speech_prob, float(nsp))

    text = " ".join(texts).strip()
    if not text:
        return ""

    if suppress_hallucinations and looks_like_stt_hallucination(text, max_no_speech_prob):
        return ""

    return text


def speech_to_text_interrupt(audio: np.ndarray) -> str:
    """STT tuned for short stop-phrase detection during TTS playback."""
    if audio.size == 0:
        return ""

    audio_16k = resample_to_16k(audio)
    model = get_whisper_model()

    kwargs = {
        # Keep interrupt STT low-latency; this path runs while audio is active.
        "beam_size": 1,
        "best_of": 1,
        "language": "en",
        "vad_filter": False,
        "condition_on_previous_text": False,
        "temperature": 0.0,
        "initial_prompt": "hey alice stop. alice stop. stop alice.",
    }

    try:
        segments, _ = model.transcribe(audio_16k, **kwargs)
    except TypeError:
        kwargs.pop("initial_prompt", None)
        segments, _ = model.transcribe(audio_16k, **kwargs)

    texts = []
    for seg in segments:
        t = (seg.text or "").strip()
        if t:
            texts.append(t)

    return " ".join(texts).strip()


def clean_for_tts(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\[\s*reply_to[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]*)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]*)\*", r"\1", text)
    text = re.sub(r"#{1,6}\s*", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)

    # Strip metadata-ish wrappers/labels if they leak into replies
    text = re.sub(r"Conversation info \(untrusted metadata\):", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[[A-Za-z]{3}\s+\d{4}-\d\d-\d\d[^\]]*\]", "", text)
    text = re.sub(r"\b(session\s*id|message[_\s-]*id|timestamp|conversation\s*info)\b\s*[:=].*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\{\s*\"message_id\".*?\}\s*", "", text, flags=re.DOTALL)

    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace('"', "").replace('\u201c', "").replace('\u201d', "")
    text = text.replace("*", "").replace("#", "").replace("_", " ")
    text = re.sub(r"[^\x20-\x7E]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > TTS_MAX_CHARS:
        text = text[:TTS_MAX_CHARS].rsplit(" ", 1)[0] + "."
    return text


# ──────────────────────────────────────────────────────────────────────────────
# Local llama-server bridge
# ──────────────────────────────────────────────────────────────────────────────
def _content_to_text(content) -> str:
    """Normalize OpenAI-style message content into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                # OpenAI-style multimodal/text chunks.
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(part.strip() for part in parts if part and part.strip()).strip()
    return ""


def _pick_text(node):
    """Extract assistant text from llama-server/OpenAI-compatible JSON.

    Be intentionally strict for /v1/chat/completions. The older generic walker
    could accidentally pick metadata strings like finish_reason='stop' or
    role='assistant', which then made Piper speak nonsense/repeated syllables.
    """
    if isinstance(node, dict):
        # Preferred OpenAI-compatible chat-completions shape:
        # { choices: [ { message: { role: 'assistant', content: '...' } } ] }
        choices = node.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message") or choice.get("delta")
                if isinstance(message, dict):
                    picked = _content_to_text(message.get("content"))
                    if picked:
                        return picked
                picked = _content_to_text(choice.get("text"))
                if picked:
                    return picked

        # Direct message/content shapes.
        message = node.get("message")
        if isinstance(message, dict):
            picked = _content_to_text(message.get("content"))
            if picked:
                return picked

        for key in ("content", "text", "reply", "output"):
            picked = _content_to_text(node.get(key))
            if picked:
                return picked

        # Controlled fallback: only recurse into likely payload containers, not
        # arbitrary metadata fields such as role, object, id, or finish_reason.
        for key in ("result", "data", "response", "assistant"):
            picked = _pick_text(node.get(key))
            if picked:
                return picked

    elif isinstance(node, list):
        for item in node:
            picked = _pick_text(item)
            if picked:
                return picked

    elif isinstance(node, str) and node.strip():
        return node.strip()

    return ""


def _query_llama_http(prompt: str, record_history: bool = True):
    """Query local llama-server using its OpenAI-compatible chat endpoint."""
    global chat_history

    messages = [{"role": "system", "content": VOICE_SYSTEM_PROMPT}]
    messages.extend(chat_history[-MAX_HISTORY_TURNS * 2:])
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": LLAMA_MODEL,
        "messages": messages,
        "temperature": LLAMA_TEMPERATURE,
        "max_tokens": LLAMA_MAX_TOKENS,
        "stream": False,
    }
    body = json.dumps(payload)
    headers = {"Content-Type": "application/json"}

    conn = None
    for attempt in range(2):
        try:
            conn = http.client.HTTPConnection(
                LLAMA_HTTP_HOST,
                LLAMA_HTTP_PORT,
                timeout=LLAMA_TIMEOUT_SEC,
            )
            conn.request("POST", LLAMA_HTTP_ENDPOINT, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="ignore")
            if resp.status != 200:
                return None

            obj = json.loads(raw)
            text = clean_for_tts(_pick_text(obj))
            if not text:
                return None

            if record_history:
                chat_history.append({"role": "user", "content": prompt})
                chat_history.append({"role": "assistant", "content": text})
                chat_history = chat_history[-MAX_HISTORY_TURNS * 2:]

            return text
        except Exception:
            if attempt == 0:
                time.sleep(0.08)
                continue
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None

    return None


def llama_ready_probe() -> bool:
    """Return True when local llama-server is answering chat requests."""
    try:
        txt = _query_llama_http("Reply with exactly: ready", record_history=False)
        return bool(txt)
    except Exception:
        return False


def wait_for_llama_ready(timeout_sec: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if llama_ready_probe():
            return True
        sleep_for = min(1.0, max(0.1, deadline - time.monotonic()))
        time.sleep(sleep_for)
    return False


def query_llama(prompt: str) -> str:
    text = _query_llama_http(prompt, record_history=True)
    return text or ""


def _pick_stream_text(node) -> str:
    """Extract text deltas from llama-server/OpenAI-compatible SSE chunks.

    Important: do not strip streamed text pieces. Many llama-server/OpenAI
    deltas carry the word boundary as a leading space, e.g. " there". Stripping
    each piece turns "is there anything" into "isthereanything" before Piper
    ever sees it.
    """
    if not isinstance(node, dict):
        return ""

    choices = node.get("choices")
    if not isinstance(choices, list):
        return ""

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        for key in ("delta", "message"):
            message = choice.get(key)
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content
                picked = _content_to_text(content)
                if picked:
                    return picked
        text = choice.get("text")
        if isinstance(text, str):
            return text
        picked = _content_to_text(text)
        if picked:
            return picked

    return ""


def _pop_speech_chunks(buffer: str, force: bool = False):
    """Return speakable chunks plus the unspoken buffer remainder."""
    buffer = re.sub(r"\s+", " ", buffer).strip()
    chunks = []

    while buffer:
        cut = -1
        for idx, ch in enumerate(buffer):
            if ch in ".!?" and idx >= 18:
                cut = idx + 1
                break

        if cut == -1 and len(buffer) > 190:
            cut = buffer.rfind(" ", 90, 170)
            if cut == -1:
                cut = 170

        if cut == -1:
            break

        chunks.append(buffer[:cut].strip())
        buffer = buffer[cut:].strip()

    if force and buffer:
        chunks.append(buffer.strip())
        buffer = ""

    return chunks, buffer


def query_llama_stream_chunks(prompt: str):
    """Stream llama-server output as TTS-friendly chunks, with non-stream fallback."""
    global chat_history

    messages = [{"role": "system", "content": VOICE_SYSTEM_PROMPT}]
    messages.extend(chat_history[-MAX_HISTORY_TURNS * 2:])
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": LLAMA_MODEL,
        "messages": messages,
        "temperature": LLAMA_TEMPERATURE,
        "max_tokens": LLAMA_MAX_TOKENS,
        "stream": True,
    }
    body = json.dumps(payload)
    headers = {"Content-Type": "application/json"}

    got_stream_text = False
    full_parts = []
    buffer = ""

    conn = None
    try:
        conn = http.client.HTTPConnection(
            LLAMA_HTTP_HOST,
            LLAMA_HTTP_PORT,
            timeout=LLAMA_TIMEOUT_SEC,
        )
        conn.request("POST", LLAMA_HTTP_ENDPOINT, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"llama-server returned HTTP {resp.status}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            try:
                obj = json.loads(data)
            except Exception:
                continue

            piece = _pick_stream_text(obj)
            if not piece:
                continue

            got_stream_text = True
            full_parts.append(piece)
            buffer += piece

            chunks, buffer = _pop_speech_chunks(buffer)
            for chunk in chunks:
                cleaned = clean_for_tts(chunk)
                if cleaned:
                    yield cleaned

        chunks, buffer = _pop_speech_chunks(buffer, force=True)
        for chunk in chunks:
            cleaned = clean_for_tts(chunk)
            if cleaned:
                yield cleaned

        answer = clean_for_tts("".join(full_parts))
        if answer:
            chat_history.append({"role": "user", "content": prompt})
            chat_history.append({"role": "assistant", "content": answer})
            chat_history = chat_history[-MAX_HISTORY_TURNS * 2:]
        return
    except Exception:
        if got_stream_text:
            return
        fallback = query_llama(prompt)
        if fallback:
            yield fallback
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# ──────────────────────────────────────────────────────────────────────────────
# Speak assistant response with interruption support
# ──────────────────────────────────────────────────────────────────────────────
def split_for_speech(text: str):
    text = clean_for_tts(text)
    if not text:
        return []

    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Keep chunks moderate so interruption stays responsive
        while len(p) > 180:
            cut = p.rfind(" ", 120, 180)
            if cut == -1:
                cut = 180
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            chunks.append(p)
    return chunks


def estimate_chunk_seconds(text: str) -> float:
    """Rough speech duration estimate so we don't queue all TTS instantly.

    Keeping sends paced ensures the interrupt monitor stays active while audio is
    still actually playing.
    """
    words = max(1, len(text.split()))
    punctuation = sum(text.count(ch) for ch in ".!?;:")
    commas = text.count(",")
    seconds = (words / 2.8) + (0.18 * punctuation) + (0.08 * commas) + 0.12
    return max(0.35, min(10.0, seconds))


def pacing_wait_seconds(text: str) -> float:
    """Wait less than full estimated playback to keep pipeline moving.

    This reduces perceived latency between chunks while still preserving
    interrupt responsiveness.
    """
    est = estimate_chunk_seconds(text)
    return max(0.12, min(0.90, est * 0.55))


def sleep_until_or_interrupt(seconds: float):
    end = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < end:
        if interrupted.is_set():
            return
        time.sleep(min(0.03, end - time.monotonic()))


def wait_for_tts_playback_drain(max_wait_sec: float = TTS_DRAIN_MAX_WAIT_SEC):
    """Keep interrupt monitor alive until queued playback is likely drained."""
    deadline = time.monotonic() + max(0.0, max_wait_sec)
    while time.monotonic() < deadline and not interrupted.is_set():
        remaining = max(0.0, (matrix_eq.audio_play_until + max(0.0, MATRIX_AUDIO_TAIL_PAD_SEC)) - time.monotonic())
        if remaining <= 0.03:
            return
        time.sleep(min(0.08, remaining))


def speak_startup_ready_once():
    """Speak a short ready cue using one-shot TTS so main audio state stays untouched."""
    global _last_tts_end_monotonic

    p1 = None
    p2 = None
    try:
        device = resolve_aplay_device()
        aplay_cmd = [
            "aplay", "-r", str(PIPER_SAMPLE_RATE), "-f", "S16_LE", "-t", "raw", "-q",
            "--buffer-time=120000", "--period-time=30000",
        ]
        if device:
            aplay_cmd += ["-D", device]

        p1 = subprocess.Popen(
            [PIPER_BIN, "--model", PIPER_MODEL, "--output_raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        p2 = subprocess.Popen(
            aplay_cmd,
            stdin=p1.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        p1.stdout.close()

        # Show normal speaking visual during intro phrase.
        matrix_eq.speech_start()

        phrase = "Hi, I'm Alice."
        p1.stdin.write((phrase + "\n").encode("utf-8"))
        p1.stdin.close()
        p1.wait(timeout=20)
        p2.wait(timeout=20)
    except Exception:
        pass
    finally:
        for proc in (p1, p2):
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass
        matrix_eq.speech_end()
        _last_tts_end_monotonic = time.monotonic()
        mic_released.set()
        interrupted.clear()
        interrupt_audio.clear()

def speak_with_interrupt(text: str):
    global _last_tts_end_monotonic

    interrupted.clear()
    tts_engine.begin_response()

    chunks = split_for_speech(text)
    spoken_full = " ".join(chunks)
    if spoken_full:
        recent_spoken_norm.append(normalize_text(spoken_full))

    interrupt_thread = threading.Thread(target=check_for_interrupt, daemon=True)
    interrupt_thread.start()

    try:
        spoken = 0
        for chunk in chunks:
            if interrupted.is_set():
                break
            if spoken >= TTS_MAX_CHARS:
                break

            ok = tts_engine.speak(chunk)
            if not ok:
                break

            spoken += len(chunk)
            sleep_until_or_interrupt(pacing_wait_seconds(chunk))

        if not interrupted.is_set():
            # No more new chunks: keep monitor alive until queued playback drains.
            matrix_eq.speech_end()
            wait_for_tts_playback_drain()
    finally:
        if interrupted.is_set():
            matrix_eq.interrupt_stop()
        else:
            matrix_eq.speech_end()

        _last_tts_end_monotonic = time.monotonic()
        interrupted.set()
        interrupt_thread.join(timeout=10)
        mic_released.wait(timeout=5)


def speak_llama_stream_with_interrupt(prompt: str) -> str:
    """Query llama-server in streaming mode and feed Piper as chunks arrive."""
    global _last_tts_end_monotonic

    interrupted.clear()
    tts_engine.begin_response()

    spoken_chunks = []
    interrupt_thread = threading.Thread(target=check_for_interrupt, daemon=True)
    interrupt_thread.start()

    try:
        spoken = 0
        for chunk in query_llama_stream_chunks(prompt):
            if interrupted.is_set():
                break

            chunk = clean_for_tts(chunk)
            if not chunk:
                continue
            if spoken >= TTS_MAX_CHARS:
                break

            remaining = max(0, TTS_MAX_CHARS - spoken)
            if len(chunk) > remaining:
                chunk = chunk[:remaining].rsplit(" ", 1)[0].strip()
                if not chunk:
                    break

            ok = tts_engine.speak(chunk)
            if not ok:
                break

            spoken_chunks.append(chunk)
            spoken += len(chunk)

            # Keep the audio queue short. This preserves barge-in responsiveness
            # while still letting llama.cpp and Piper overlap most of the time.
            while not interrupted.is_set():
                queued = matrix_eq.audio_play_until - time.monotonic()
                if queued <= MAX_TTS_QUEUE_AHEAD_SEC:
                    break
                time.sleep(0.03)

        answer = clean_for_tts(" ".join(spoken_chunks))
        if answer:
            recent_spoken_norm.append(normalize_text(answer))

        if not interrupted.is_set():
            matrix_eq.speech_end()
            wait_for_tts_playback_drain()

        return answer
    finally:
        if interrupted.is_set():
            matrix_eq.interrupt_stop()
        else:
            matrix_eq.speech_end()

        _last_tts_end_monotonic = time.monotonic()
        interrupted.set()
        interrupt_thread.join(timeout=10)
        mic_released.wait(timeout=5)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    try:
        matrix_eq.startup_wait_start()
        if wait_for_llama_ready(90.0):
            matrix_eq.startup_wait_stop()
            speak_startup_ready_once()
        else:
            matrix_eq.startup_wait_stop()
    except Exception:
        try:
            matrix_eq.startup_wait_stop()
        except Exception:
            pass

    try:
        wait_for_mic_ready(MIC_STARTUP_WAIT_SEC)
    except Exception:
        pass

    matrix_eq.listening_start()

    while True:
        try:
            if interrupt_audio:
                # Captured barge-in audio already exists; skip listen animation.
                audio = interrupt_audio.pop()
                matrix_eq.thinking_start()
            else:
                matrix_eq.listening_start()
                audio = listen_for_utterance(on_speech_start=matrix_eq.thinking_start)

            if audio.size == 0:
                matrix_eq.listening_start()
                continue

            query = speech_to_text(audio)
            if not query or len(query) <= 2:
                matrix_eq.listening_start()
                continue
            if is_interrupt_stop_command(query):
                # Treat late/standalone stop command as a local control utterance.
                matrix_eq.listening_start()
                continue
            if looks_like_echo(query):
                matrix_eq.listening_start()
                continue

            log(f"You: {query}")
            answer = speak_llama_stream_with_interrupt(query)
            if not answer:
                log("Local llama-server not reachable yet; skipping spoken error")
                matrix_eq.listening_start()
                continue

            log(f"AI: {answer}")
            matrix_eq.listening_start()

        except KeyboardInterrupt:
            tts_engine.stop()
            matrix_eq.idle()
            break
        except Exception as e:
            log(f"Loop error: {e}")
            matrix_eq.listening_start()
            time.sleep(0.5)


if __name__ == "__main__":
    main()
