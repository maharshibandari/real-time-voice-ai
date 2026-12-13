"""Closed-set streaming recogniser: DTW over twelve command templates.

This is a *stand-in* for speech recognition, not a speech recogniser. It knows
twelve command sentences and nothing else. It exists so the streaming
machinery around it (partials, endpointing, barge-in, turn state) can be built
and tested without a model download, and so the repo runs on a bare machine.
``voice_ai/backends.py`` is the seam where a real acoustic model plugs in.

How it works:

1. Each command is synthesised word by word by ``voice_ai.tts``; the log-mel
   frames of the whole command become a template, and the frame index where
   each word ends is recorded.
2. A finished utterance is scored against every template with DTW anchored at
   both ends, normalised by the path length. The cheapest template below the
   cost threshold is the command.
3. While the person is still speaking, the growing prefix is scored with the
   template end left free, so the alignment ends wherever the audio has got to.
   Words whose template frames the alignment covers become the partial
   transcript. The streaming wrapper never un-says a word it has shown.

Features are log-mel with per-frame mean and variance normalisation: cheap,
and it removes level differences between one recording and another without
letting a single utterance drag the template statistics around.

The DTW accumulator is swept by diagonals, so each diagonal is one vectorised
numpy operation instead of a Python loop over cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import tts
from .audio import log_mel, trim_silence

COMMANDS: list[str] = [
    "hello",
    "what is the weather",
    "what time is it",
    "what is your name",
    "thank you",
    "stop",
    "repeat that please",
    "help",
    "goodbye",
    "how are you",
    "what can you do",
    "say that again",
]

MIN_AUDIO_SAMPLES = 2400  # 150 ms: below this there is nothing to recognise

# Two speaking-rate variants per command. One template at 1.0x leaves the
# slowest and fastest renderings too close to the out-of-set utterances; two
# templates open a gap that a single cost threshold can sit in.
DEFAULT_SPEEDS = (0.92, 1.08)


def features(audio: np.ndarray) -> np.ndarray:
    """Log-mel with per-frame mean and variance normalisation."""
    mel = log_mel(audio)
    mel = mel - mel.mean(axis=1, keepdims=True)
    return mel / (mel.std(axis=1, keepdims=True) + 1e-3)


def _dtw(utt: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """Full DTW accumulator, shape (len(utt), len(tpl))."""
    n, m = utt.shape[0], tpl.shape[0]
    diff = utt[:, None, :] - tpl[None, :, :]
    cost = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    inf = float("inf")
    acc = np.full((n, m), inf, dtype=np.float64)
    for d in range(n + m - 1):
        i = np.arange(max(0, d - m + 1), min(n - 1, d) + 1)
        j = d - i
        best = np.full(i.shape, inf)
        up = i >= 1
        if up.any():
            best[up] = acc[i[up] - 1, j[up]]
        diag = (i >= 1) & (j >= 1)
        if diag.any():
            best[diag] = np.minimum(best[diag], acc[i[diag] - 1, j[diag] - 1])
        left = j >= 1
        if left.any():
            best[left] = np.minimum(best[left], acc[i[left], j[left] - 1])
        if d == 0:
            best = np.zeros(1)
        acc[i, j] = cost[i, j] + best
    return acc


def anchored_cost(acc: np.ndarray) -> float:
    n, m = acc.shape
    return float(acc[n - 1, m - 1] / max(n, m))


def prefix_end(acc: np.ndarray) -> tuple[float, int]:
    n = acc.shape[0]
    last = acc[n - 1, :]
    j_end = int(np.argmin(last))
    return float(last[j_end] / n), j_end


@dataclass
class CommandTemplate:
    command: str
    words: list[str]
    mel: np.ndarray
    word_end_frames: list[int]


@dataclass
class DecodeResult:
    command: str = ""
    words: list[str] = field(default_factory=list)
    cost: float = float("inf")

    @property
    def text(self) -> str:
        return " ".join(self.words)

    @property
    def known(self) -> bool:
        return bool(self.command)


def build_templates(
    sentences: list[str] | None = None,
    speeds: tuple[float, ...] = DEFAULT_SPEEDS,
    seed: int = 7,
) -> list[CommandTemplate]:
    """Synthesise every command once per speaking rate and keep its mel frames."""
    out: list[CommandTemplate] = []
    for speed in speeds:
        for command in sentences or COMMANDS:
            words = command.split()
            pieces: list[np.ndarray] = []
            ends: list[int] = []
            total = 0
            for word in words:
                audio = tts.synthesize(word, speed=speed, seed=seed)
                pieces.append(audio)
                total += audio.size
                ends.append(int(total / 160))
            out.append(
                CommandTemplate(
                    command=command,
                    words=words,
                    mel=features(np.concatenate(pieces)),
                    word_end_frames=ends,
                )
            )
    return out


class Recognizer:
    """Closed-set decoder: twelve commands, one DTW score each."""

    def __init__(
        self,
        templates: list[CommandTemplate] | None = None,
        max_cost: float = 1.7,
        duration_penalty: float = 1.0,
    ) -> None:
        self.templates = templates if templates is not None else build_templates()
        self.max_cost = max_cost
        self.duration_penalty = duration_penalty

    def _score(self, utt: np.ndarray, tpl: CommandTemplate) -> float:
        acc = _dtw(utt, tpl.mel)
        cost = anchored_cost(acc)
        n, m = utt.shape[0], tpl.mel.shape[0]
        cost *= 1.0 + self.duration_penalty * abs(n - m) / max(n, m)
        return cost

    def decode(self, audio: np.ndarray) -> DecodeResult:
        """Score a finished utterance. Returns an empty result when it is not a command."""
        audio = trim_silence(audio)
        if audio.size < MIN_AUDIO_SAMPLES:
            return DecodeResult()
        utt = features(audio)
        scored = sorted((self._score(utt, t), t.command, t.words) for t in self.templates)
        cost, command, words = scored[0]
        if cost > self.max_cost:
            return DecodeResult(command="", words=[], cost=cost)
        return DecodeResult(command=command, words=list(words), cost=cost)

    def decode_partial(self, audio: np.ndarray) -> DecodeResult:
        """Score a growing prefix. Words covered by the alignment are returned."""
        audio = trim_silence(audio)
        if audio.size < MIN_AUDIO_SAMPLES:
            return DecodeResult()
        utt = features(audio)
        best: tuple[float, CommandTemplate, int] | None = None
        for tpl in self.templates:
            acc = _dtw(utt, tpl.mel)
            cost, j_end = prefix_end(acc)
            if best is None or cost < best[0]:
                best = (cost, tpl, j_end)
        assert best is not None
        cost, tpl, j_end = best
        if cost > self.max_cost:
            return DecodeResult(command="", words=[], cost=cost)
        words = [w for w, end in zip(tpl.words, tpl.word_end_frames) if end <= j_end + 2]
        return DecodeResult(command=tpl.command if len(words) == len(tpl.words) else "", words=words, cost=cost)


class StreamingRecognizer:
    """Accumulates audio and exposes a monotone partial transcript."""

    def __init__(self, recognizer: Recognizer | None = None, update_every_ms: int = 250) -> None:
        self.recognizer = recognizer or Recognizer()
        self.update_every_ms = update_every_ms
        self.reset()

    def reset(self) -> None:
        self._audio = np.zeros(0, dtype=np.float32)
        self._words: list[str] = []
        self._since_update_ms = 0

    @property
    def partial(self) -> str:
        return " ".join(self._words)

    @property
    def audio(self) -> np.ndarray:
        return self._audio

    def push(self, frame: np.ndarray) -> str | None:
        """Add a 20 ms frame. Returns a new partial transcript when it changed."""
        self._audio = np.concatenate([self._audio, np.asarray(frame, dtype=np.float32)])
        self._since_update_ms += 20
        if self._since_update_ms < self.update_every_ms:
            return None
        self._since_update_ms = 0
        result = self.recognizer.decode_partial(self._audio)
        if len(result.words) > len(self._words):
            self._words = list(result.words)
            return self.partial
        return None

    def final(self) -> DecodeResult:
        result = self.recognizer.decode(self._audio)
        self._words = list(result.words)
        return result
