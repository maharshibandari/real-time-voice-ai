"""Optional real-model backends, behind the same interface as the stand-ins.

Nothing in the default path imports this module. It exists so that swapping the
stand-in recogniser for a real acoustic model is a two-line change, and so the
seam is visible instead of implied.

The Vosk adapter below needs the optional dependency and a model directory:

    pip install -e ".[vosk]"
    python -c "import voice_ai.backends as b; print(b.VoskRecognizer('model'))"

None of the numbers in the README come from this adapter. It was not exercised
on the machine that built this repo, because that machine has no Vosk model, and
saying otherwise would be a lie about what was measured.
"""

from __future__ import annotations

import json

import numpy as np


class BackendUnavailable(RuntimeError):
    """Raised when an optional backend's dependency or model is missing."""


class VoskRecognizer:
    """Drop-in replacement for ``voice_ai.asr.Recognizer`` using Vosk.

    Vosk wants 16 kHz mono int16 and a model directory on disk. ``decode`` keeps
    the same contract: audio in, ``DecodeResult`` out, empty ``command`` when the
    model returns nothing.
    """

    def __init__(self, model_path: str, sample_rate: int = 16000) -> None:
        try:
            from vosk import KaldiRecognizer, Model
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise BackendUnavailable(
                'Vosk is not installed. Run: pip install -e ".[vosk]"'
            ) from exc
        try:
            self._model = Model(model_path)
        except Exception as exc:  # pragma: no cover - depends on the model on disk
            raise BackendUnavailable(f"could not load the Vosk model at {model_path!r}: {exc}") from exc
        self._kaldi = KaldiRecognizer
        self._recognizer = KaldiRecognizer(self._model, sample_rate)
        self.max_cost = float("nan")

    def decode(self, audio: np.ndarray):
        from .asr import DecodeResult

        pcm = np.clip(audio, -1.0, 1.0)
        self._recognizer.AcceptWaveform((pcm * 32767).astype("<i2").tobytes())
        payload = json.loads(self._recognizer.FinalResult())
        text = (payload.get("text") or "").strip()
        return DecodeResult(command=text, words=text.split(), cost=float("nan"))


def vosk_available() -> bool:
    """True when the optional dependency imports, without needing a model."""
    try:
        import vosk  # noqa: F401
    except ImportError:
        return False
    return True
