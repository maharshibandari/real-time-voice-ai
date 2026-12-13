"""Energy-based voice activity detection with an adaptive noise floor.

Design notes that the tests pin down:

* A frame counts as speech when it is ``noise_margin_db`` above the tracked
  noise floor (and above an absolute floor). The floor is tracked with an
  exponential moving average that only updates on non-speech frames, so a
  long utterance does not drag the threshold up with it.
* Onset needs ``onset_frames`` consecutive speech frames, which rejects
  single-frame clicks and door slams.
* An utterance ends after ``release_ms`` of continuous silence. That number is
  the whole reason the assistant does not cut people off: a natural pause
  between clauses is 200-600 ms, so the release window has to sit above that.
  It is also the dominant term in the latency budget (see README).
* ``min_speech_ms`` rejects bursts too short to be a word.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio import FRAME_MS, rms_db


@dataclass
class VadConfig:
    onset_frames: int = 3
    release_ms: int = 700
    min_speech_ms: int = 120
    noise_margin_db: float = 9.0
    absolute_floor_db: float = -45.0
    noise_ema: float = 0.05
    max_utterance_ms: int = 15000
    init_noise_db: float = -65.0

    def __post_init__(self) -> None:
        if self.release_ms < 100:
            raise ValueError("release_ms below 100 would cut people off mid-sentence")


@dataclass
class VadEvent:
    kind: str  # "speech_start" | "speech_end" | "speech" | "silence"
    t_ms: int
    reason: str = ""
    level_db: float = 0.0
    extra: dict = field(default_factory=dict)


class Vad:
    """Frame-by-frame VAD. Feed 20 ms float frames, get events back."""

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        self.noise_db = self.config.init_noise_db
        self.in_speech = False
        self.speech_ms = 0
        self.silence_ms = 0
        self.utterance_ms = 0
        self.consecutive_speech = 0
        self.t_ms = 0

    @property
    def threshold_db(self) -> float:
        return max(self.noise_db + self.config.noise_margin_db, self.config.absolute_floor_db)

    def process(self, frame: np.ndarray) -> VadEvent:
        level = rms_db(frame)
        speech_like = level > self.threshold_db
        kind = "silence"
        reason = ""

        if not self.in_speech:
            if speech_like:
                self.consecutive_speech += 1
            else:
                self.consecutive_speech = 0
                self.noise_db = (1 - self.config.noise_ema) * self.noise_db + (
                    self.config.noise_ema * level
                )
            if self.consecutive_speech >= self.config.onset_frames:
                self.in_speech = True
                self.speech_ms = self.consecutive_speech * FRAME_MS
                self.silence_ms = 0
                self.utterance_ms = self.speech_ms
                kind = "speech_start"
            elif speech_like:
                kind = "speech"
        else:
            self.utterance_ms += FRAME_MS
            if speech_like:
                self.speech_ms += FRAME_MS
                self.silence_ms = 0
                kind = "speech"
            else:
                self.silence_ms += FRAME_MS

            if self.utterance_ms >= self.config.max_utterance_ms:
                reason = "max_duration"
            elif self.silence_ms >= self.config.release_ms:
                reason = "silence"

            if reason:
                voiced_ms = self.speech_ms
                self.in_speech = False
                self.consecutive_speech = 0
                self.speech_ms = 0
                self.silence_ms = 0
                self.utterance_ms = 0
                if reason == "silence" and voiced_ms < self.config.min_speech_ms:
                    kind = "silence"
                else:
                    kind = "speech_end"

        event = VadEvent(kind=kind, t_ms=self.t_ms, level_db=level, reason=reason)
        self.t_ms += FRAME_MS
        return event

    def reset(self) -> None:
        self.in_speech = False
        self.speech_ms = 0
        self.silence_ms = 0
        self.utterance_ms = 0
        self.consecutive_speech = 0


def segments(samples: np.ndarray, config: VadConfig | None = None) -> list[tuple[int, int]]:
    """Run the VAD over a whole buffer and return (start_ms, end_ms) segments."""
    from .audio import FRAME_SAMPLES

    vad = Vad(config)
    out: list[tuple[int, int]] = []
    start = 0
    for i in range(0, len(samples) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        ev = vad.process(samples[i : i + FRAME_SAMPLES])
        if ev.kind == "speech_start":
            start = ev.t_ms
        elif ev.kind == "speech_end":
            out.append((start, ev.t_ms + FRAME_MS))
    if vad.in_speech:
        out.append((start, vad.t_ms))
    return out
