# Microphone / VAD Tuning

Brief guide for tuning normal speech detection. Change one setting at a time, test, then keep or revert.

## Main settings

```python
VAD_THRESHOLD = 0.020
SPEECH_START_FRAMES = 3
SILENCE_END_FRAMES = 44
MIN_SPEECH_SECONDS = 0.4
MIN_VOICED_RATIO = 0.18
ECHO_SUPPRESS_AFTER_TTS_SEC = 0.35
```

## What to change

- `VAD_THRESHOLD`
  - Lower = hears quieter/farther speech.
  - Higher = ignores room noise better.
  - Try `0.008` to `0.030`.

- `SPEECH_START_FRAMES`
  - Lower = starts recording faster.
  - Higher = fewer false starts.
  - Try `1` to `4`.

- `SILENCE_END_FRAMES`
  - Lower = responds sooner after you stop talking.
  - Higher = less likely to cut off pauses.
  - At `VAD_FRAME_MS = 20`, each frame is about 20 ms.
  - `44` is about 880 ms.

- `MIN_SPEECH_SECONDS`
  - Lower = accepts short commands more easily.
  - Higher = filters accidental blips.
  - Try `0.20` to `0.50`.

- `MIN_VOICED_RATIO`
  - Lower = more permissive for weak/far mics.
  - Higher = rejects noisy clips better.
  - Try `0.08` to `0.25`.

- `ECHO_SUPPRESS_AFTER_TTS_SEC`
  - Lower = faster turn-taking after speech output.
  - Higher = less chance of hearing its own speaker tail.
  - Try `0.15` to `0.50`.

## Quick fixes

- Need to speak too loudly or too close:
  - Lower `VAD_THRESHOLD`
  - Lower `SPEECH_START_FRAMES`
  - Lower `MIN_VOICED_RATIO`

- Long delay after you stop speaking:
  - Lower `SILENCE_END_FRAMES`
  - Optionally lower `ECHO_SUPPRESS_AFTER_TTS_SEC`

- Gets cut off mid-sentence:
  - Increase `SILENCE_END_FRAMES`
  - Slightly increase `MIN_SPEECH_SECONDS`

- Random noise triggers recording:
  - Increase `VAD_THRESHOLD`
  - Increase `SPEECH_START_FRAMES`
  - Increase `MIN_VOICED_RATIO`

## Suggested tuning order

1. `VAD_THRESHOLD`
2. `SPEECH_START_FRAMES`
3. `SILENCE_END_FRAMES`
4. `MIN_VOICED_RATIO`
5. `MIN_SPEECH_SECONDS`
6. `ECHO_SUPPRESS_AFTER_TTS_SEC`

Test each change with a normal sentence, a short command, and a sentence with a brief pause.
