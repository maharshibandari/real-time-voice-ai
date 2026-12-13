"""Regenerate every committed WAV fixture.

The fixtures are synthesised by the repo's own stand-in voice rather than
recorded from a person, because a human recording would need a licensed voice
and a microphone in CI. They are deterministic: same script, same bytes.

    python scripts/make_fixtures.py

Writes:
    fixtures/demo-weather.wav       demo clip the browser streams (mic-free demo)
    fixtures/demo-time.wav          second demo clip
    tests/fixtures/speech.wav       one utterance, silence around it
    tests/fixtures/pause.wav        one utterance with a 320 ms pause inside it
    tests/fixtures/long_pause.wav   two utterances separated by 1 s of silence
    tests/fixtures/silence.wav      silence only
    tests/fixtures/noise.wav        low-level noise, no speech
    tests/fixtures/quiet.wav        the same utterance at 0.15 gain
"""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR = 16000


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"{path.relative_to(ROOT)}  {audio.size / SR:.2f}s")


def silence(ms: int) -> np.ndarray:
    return np.zeros(int(SR * ms / 1000), dtype=np.float32)


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT))
    from voice_ai import tts

    speech = tts.synthesize("what is the weather", seed=101)
    second = tts.synthesize("thank you", seed=103)
    time_speech = tts.synthesize("what time is it", seed=105)

    write_wav(ROOT / "fixtures" / "demo-weather.wav", np.concatenate([silence(400), speech, silence(1500)]))
    write_wav(ROOT / "fixtures" / "demo-time.wav", np.concatenate([silence(400), time_speech, silence(1500)]))
    write_wav(ROOT / "tests" / "fixtures" / "speech.wav", np.concatenate([silence(500), speech, silence(1200)]))
    write_wav(
        ROOT / "tests" / "fixtures" / "pause.wav",
        np.concatenate([silence(500), speech[: len(speech) // 2], silence(320), speech[len(speech) // 2 :], silence(1200)]),
    )
    write_wav(
        ROOT / "tests" / "fixtures" / "long_pause.wav",
        np.concatenate([silence(500), speech, silence(1000), second, silence(1200)]),
    )
    write_wav(ROOT / "tests" / "fixtures" / "silence.wav", silence(2000))
    rng = np.random.default_rng(5)
    write_wav(ROOT / "tests" / "fixtures" / "noise.wav", (rng.normal(0, 0.002, SR * 2)).astype(np.float32))
    write_wav(ROOT / "tests" / "fixtures" / "quiet.wav", np.concatenate([silence(500), speech * 0.15, silence(1200)]))


if __name__ == "__main__":
    main()
