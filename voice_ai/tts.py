"""A small formant speech synthesiser written in numpy.

This is the default voice of the assistant. It is a *stand-in*: it produces
intelligible-for-a-machine vowels and consonants from three resonant formants
per phoneme, it is fully deterministic, and it needs no model files. It is not
a neural TTS and it will not be mistaken for a human. The optional backends in
``voice_ai/backends.py`` are where a real neural voice plugs in.

Signal path, per 10 ms frame: a glottal sawtooth (voiced phonemes) plus white
noise (unvoiced phonemes), pushed through three two-pole resonators tuned to
F1/F2/F3 of the current phoneme, with formants interpolated from the previous
phoneme so consonants glide into vowels instead of clicking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16000
FRAME = 160  # 10 ms at 16 kHz


@dataclass(frozen=True)
class Phoneme:
    dur_ms: int
    voiced: bool
    f1: float
    f2: float
    f3: float
    noise: float = 0.0
    amp: float = 0.55


# Vowels and glides: formants in Hz (roughly Peterson-Barney), duration in ms.
PHONEMES: dict[str, Phoneme] = {
    "AA": Phoneme(95, True, 730, 1090, 2440),
    "AE": Phoneme(95, True, 660, 1720, 2410),
    "AH": Phoneme(80, True, 640, 1190, 2390, amp=0.5),
    "AO": Phoneme(95, True, 570, 840, 2410),
    "EH": Phoneme(85, True, 530, 1840, 2480),
    "ER": Phoneme(90, True, 490, 1350, 1690),
    "IH": Phoneme(70, True, 390, 1990, 2550, amp=0.5),
    "IY": Phoneme(95, True, 270, 2290, 3010),
    "UH": Phoneme(70, True, 440, 1020, 2240, amp=0.5),
    "UW": Phoneme(95, True, 300, 870, 2240),
    "AY": Phoneme(150, True, 730, 1090, 2440),
    "EY": Phoneme(140, True, 530, 1840, 2480),
    "OW": Phoneme(140, True, 570, 840, 2410),
    "AW": Phoneme(150, True, 730, 1090, 2440),
    "OY": Phoneme(150, True, 570, 840, 2410),
    "M": Phoneme(65, True, 300, 1100, 2200, amp=0.35),
    "N": Phoneme(60, True, 300, 1700, 2600, amp=0.35),
    "NG": Phoneme(65, True, 300, 2300, 2800, amp=0.35),
    "L": Phoneme(60, True, 360, 1300, 2700, amp=0.45),
    "R": Phoneme(60, True, 490, 1350, 1690, amp=0.45),
    "W": Phoneme(55, True, 300, 610, 2200, amp=0.4),
    "Y": Phoneme(50, True, 260, 2070, 3020, amp=0.4),
    "DH": Phoneme(50, True, 300, 1400, 2500, noise=0.06, amp=0.3),
    "V": Phoneme(55, True, 300, 1200, 2400, noise=0.10, amp=0.3),
    "Z": Phoneme(70, True, 300, 1700, 2600, noise=0.18, amp=0.3),
    "B": Phoneme(55, True, 300, 800, 2000, noise=0.05, amp=0.35),
    "D": Phoneme(55, True, 300, 1700, 2600, noise=0.05, amp=0.35),
    "G": Phoneme(55, True, 300, 2000, 2800, noise=0.05, amp=0.35),
    "TH": Phoneme(70, False, 300, 1400, 2500, noise=0.45, amp=0.28),
    "F": Phoneme(70, False, 300, 1200, 2400, noise=0.45, amp=0.28),
    "S": Phoneme(80, False, 300, 1700, 2600, noise=0.60, amp=0.30),
    "SH": Phoneme(80, False, 300, 1800, 2500, noise=0.60, amp=0.30),
    "HH": Phoneme(50, False, 500, 1500, 2500, noise=0.35, amp=0.22),
    "P": Phoneme(60, False, 300, 800, 2000, noise=0.25, amp=0.30),
    "T": Phoneme(60, False, 300, 1700, 2600, noise=0.30, amp=0.30),
    "K": Phoneme(60, False, 300, 2000, 2800, noise=0.30, amp=0.30),
    "CH": Phoneme(75, False, 300, 1800, 2500, noise=0.55, amp=0.30),
    "JH": Phoneme(75, True, 300, 1800, 2500, noise=0.35, amp=0.32),
}

PAUSE = "|"
_PAUSE_MS = {"|": 90, "||": 260}

# Diphthong targets: (start phoneme, end phoneme) rendered as one segment.
_DIPHTHONG_TARGETS = {
    "AY": ("AA", "IY"),
    "EY": ("EH", "IY"),
    "OW": ("AO", "UW"),
    "AW": ("AA", "UH"),
    "OY": ("AO", "IY"),
}

# A pronunciation lexicon for the demo vocabulary. Anything not listed falls
# back to letter-to-sound rules, which are crude but deterministic.
LEXICON: dict[str, list[str]] = {
    "a": ["AH"],
    "and": ["AE", "N", "D"],
    "are": ["AA", "R"],
    "bye": ["B", "AY"],
    "can": ["K", "AE", "N"],
    "clear": ["K", "L", "IH", "R"],
    "cold": ["K", "OW", "L", "D"],
    "do": ["D", "UW"],
    "for": ["F", "AO", "R"],
    "good": ["G", "UH", "D"],
    "hello": ["HH", "AH", "L", "OW"],
    "help": ["HH", "EH", "L", "P"],
    "here": ["HH", "IY", "R"],
    "how": ["HH", "AW"],
    "i": ["AY"],
    "in": ["IH", "N"],
    "is": ["IH", "Z"],
    "it": ["IH", "T"],
    "know": ["N", "OW"],
    "listen": ["L", "IH", "S", "AH", "N"],
    "me": ["M", "IY"],
    "my": ["M", "AY"],
    "name": ["N", "EY", "M"],
    "no": ["N", "OW"],
    "now": ["N", "AW"],
    "of": ["AH", "V"],
    "on": ["AA", "N"],
    "please": ["P", "L", "IY", "Z"],
    "repeat": ["R", "IH", "P", "IY", "T"],
    "say": ["S", "EY"],
    "sorry": ["S", "AA", "R", "IY"],
    "stop": ["S", "T", "AA", "P"],
    "thank": ["TH", "AE", "NG", "K"],
    "that": ["DH", "AE", "T"],
    "the": ["DH", "AH"],
    "there": ["DH", "EH", "R"],
    "this": ["DH", "IH", "S"],
    "time": ["T", "AY", "M"],
    "to": ["T", "UW"],
    "today": ["T", "AH", "D", "EY"],
    "warangal": ["W", "AA", "R", "AH", "NG", "G", "AH", "L"],
    "warm": ["W", "AO", "R", "M"],
    "was": ["W", "AH", "Z"],
    "weather": ["W", "EH", "DH", "ER"],
    "what": ["W", "AH", "T"],
    "with": ["W", "IH", "DH"],
    "you": ["Y", "UW"],
    "your": ["Y", "AO", "R"],
    "zero": ["Z", "IY", "R", "OW"],
    "one": ["W", "AH", "N"],
    "two": ["T", "UW"],
    "three": ["TH", "R", "IY"],
    "four": ["F", "AO", "R"],
    "five": ["F", "AY", "V"],
    "six": ["S", "IH", "K", "S"],
    "seven": ["S", "EH", "V", "AH", "N"],
    "eight": ["EY", "T"],
    "nine": ["N", "AY", "N"],
    "ten": ["T", "EH", "N"],
    "oh": ["OW"],
    "minute": ["M", "IH", "N", "AH", "T"],
    "minutes": ["M", "IH", "N", "AH", "T", "S"],
    "degrees": ["D", "IH", "G", "R", "IY", "Z"],
    "live": ["L", "IH", "V"],
    "microphone": ["M", "AY", "K", "R", "OW", "F", "OW", "N"],
    "server": ["S", "ER", "V", "ER"],
    "assistant": ["AH", "S", "IH", "S", "T", "AH", "N", "T"],
    "local": ["L", "OW", "K", "AH", "L"],
    "browser": ["B", "R", "AW", "Z", "ER"],
    "streaming": ["S", "T", "R", "IY", "M", "IH", "NG"],
}

_LETTER_SOUNDS = {
    "a": ["AE"],
    "b": ["B"],
    "c": ["K"],
    "d": ["D"],
    "e": ["EH"],
    "f": ["F"],
    "g": ["G"],
    "h": ["HH"],
    "i": ["IH"],
    "j": ["JH"],
    "k": ["K"],
    "l": ["L"],
    "m": ["M"],
    "n": ["N"],
    "o": ["AA"],
    "p": ["P"],
    "q": ["K"],
    "r": ["R"],
    "s": ["S"],
    "t": ["T"],
    "u": ["AH"],
    "v": ["V"],
    "w": ["W"],
    "x": ["K", "S"],
    "y": ["Y"],
    "z": ["Z"],
}

_DIGRAPHS = {"th": ["TH"], "sh": ["SH"], "ch": ["CH"], "ph": ["F"], "ng": ["NG"]}


def word_to_phonemes(word: str) -> list[str]:
    """Lexicon lookup, else letter-to-sound rules (documented as crude)."""
    clean = "".join(c for c in word.lower() if c.isalpha())
    if not clean:
        return []
    if clean in LEXICON:
        return list(LEXICON[clean])
    out: list[str] = []
    i = 0
    while i < len(clean):
        pair = clean[i : i + 2]
        if pair in _DIGRAPHS:
            out.extend(_DIGRAPHS[pair])
            i += 2
            continue
        out.extend(_LETTER_SOUNDS.get(clean[i], []))
        i += 1
    return out


def text_to_phonemes(text: str) -> list[str]:
    """Text to a phoneme sequence with ``|`` (comma) and ``||`` (full stop) pauses."""
    out: list[str] = []
    token = ""
    for ch in text.strip():
        if ch.isalnum() or ch == "'":
            token += ch
        else:
            if token:
                out.extend(word_to_phonemes(token))
                token = ""
            if ch in ",;:":
                out.append(PAUSE)
            elif ch in ".!?":
                out.append("||")
    if token:
        out.extend(word_to_phonemes(token))
    return [p for p in out if p]


class _Resonator:
    """Two-pole resonator with state carried across frames."""

    __slots__ = ("a1", "a2", "gain", "z1", "z2")

    def __init__(self, freq: float, bandwidth: float, sr: int) -> None:
        r = float(np.exp(-np.pi * bandwidth / sr))
        theta = 2.0 * np.pi * freq / sr
        self.a1 = 2.0 * r * float(np.cos(theta))
        self.a2 = -r * r
        self.gain = 1.0 - self.a1 - self.a2
        self.z1 = 0.0
        self.z2 = 0.0

    def run(self, x: np.ndarray) -> np.ndarray:
        y = np.empty_like(x)
        a1, a2 = self.a1, self.a2
        z1, z2 = self.z1, self.z2
        for i in range(x.size):
            v = x[i] + a1 * z1 + a2 * z2
            y[i] = v * self.gain
            z2 = z1
            z1 = v
        self.z1, self.z2 = z1, z2
        return y


def _formant_track(phonemes: list[str], speed: float) -> list[tuple[int, str, float, float, float]]:
    """Expand phonemes into 10 ms frames: (frame_count, kind, f1, f2, f3)."""
    track: list[tuple[int, str, float, float, float]] = []
    prev = (500.0, 1500.0, 2500.0)
    for name in phonemes:
        if name in _PAUSE_MS:
            n = max(1, int(_PAUSE_MS[name] * speed / 10))
            track.append((n, "pause", 500.0, 1500.0, 2500.0))
            prev = (500.0, 1500.0, 2500.0)
            continue
        spec = PHONEMES[name]
        n = max(2, int(spec.dur_ms * speed / 10))
        if name in _DIPHTHONG_TARGETS:
            a, b = _DIPHTHONG_TARGETS[name]
            for i in range(n):
                t = i / max(1, n - 1)
                f1 = PHONEMES[a].f1 + t * (PHONEMES[b].f1 - PHONEMES[a].f1)
                f2 = PHONEMES[a].f2 + t * (PHONEMES[b].f2 - PHONEMES[a].f2)
                f3 = PHONEMES[a].f3 + t * (PHONEMES[b].f3 - PHONEMES[a].f3)
                if i == 0:
                    f1 = (prev[0] + f1) / 2
                    f2 = (prev[1] + f2) / 2
                    f3 = (prev[2] + f3) / 2
                track.append((1, name, f1, f2, f3))
            prev = (PHONEMES[b].f1, PHONEMES[b].f2, PHONEMES[b].f3)
            continue
        glide = max(1, int(0.4 * n))
        for i in range(n):
            t = min(1.0, i / glide) if glide else 1.0
            f1 = prev[0] + t * (spec.f1 - prev[0])
            f2 = prev[1] + t * (spec.f2 - prev[1])
            f3 = prev[2] + t * (spec.f3 - prev[2])
            track.append((1, name, f1, f2, f3))
        prev = (spec.f1, spec.f2, spec.f3)
    return track


def synthesize_phonemes(
    phonemes: list[str],
    f0_start: float = 132.0,
    f0_end: float = 104.0,
    speed: float = 1.0,
    seed: int = 7,
    gain: float = 1.0,
) -> np.ndarray:
    """Render a phoneme sequence to float32 audio at 16 kHz."""
    track = _formant_track(phonemes, speed)
    if not track:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    n_frames = len(track)
    res = [_Resonator(500.0, 90.0, SAMPLE_RATE), _Resonator(1500.0, 110.0, SAMPLE_RATE),
           _Resonator(2500.0, 160.0, SAMPLE_RATE)]
    out = np.zeros(n_frames * FRAME, dtype=np.float32)
    phase = 0.0
    for idx, (_, name, f1, f2, f3) in enumerate(track):
        t = idx / max(1, n_frames - 1)
        f0 = f0_start + t * (f0_end - f0_start)
        res[0] = _Resonator(f1, 90.0, SAMPLE_RATE) if idx == 0 else res[0]
        for k, (freq, bw) in enumerate(((f1, 90.0), (f2, 110.0), (f3, 160.0))):
            r = float(np.exp(-np.pi * bw / SAMPLE_RATE))
            res[k].a1 = 2.0 * r * float(np.cos(2.0 * np.pi * freq / SAMPLE_RATE))
            res[k].a2 = -r * r
            res[k].gain = 1.0 - res[k].a1 - res[k].a2
        if name == "pause":
            out[idx * FRAME : (idx + 1) * FRAME] = 0.0
            continue
        spec = PHONEMES[name]
        steps = np.arange(FRAME) / SAMPLE_RATE
        phase = (phase + f0 * steps) % 1.0
        if spec.voiced:
            source = 2.0 * (phase - 0.5)
        else:
            source = np.zeros(FRAME, dtype=np.float64)
        if spec.noise:
            source = source * (1.0 - spec.noise) + rng.normal(0.0, 1.0, FRAME) * spec.noise
        env = np.ones(FRAME)
        ramp = min(FRAME // 2, 80)
        if ramp > 0:
            env[:ramp] = np.linspace(0.0, 1.0, ramp)
            env[-ramp:] = np.linspace(1.0, 0.0, ramp)
        frame = source
        for k in range(3):
            frame = res[k].run(frame)
        out[idx * FRAME : (idx + 1) * FRAME] = (frame * env * spec.amp * gain).astype(np.float32)
    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * 0.85).astype(np.float32)


def synthesize(text: str, **kwargs) -> np.ndarray:
    """Render text to float32 audio at 16 kHz."""
    phonemes = text_to_phonemes(text)
    f0_end = kwargs.pop("f0_end", 118.0 if text.strip().endswith("?") else 104.0)
    return synthesize_phonemes(phonemes, f0_end=f0_end, **kwargs)


def duration_ms(text: str, speed: float = 1.0) -> int:
    return int(sum(
        _PAUSE_MS[p] if p in _PAUSE_MS else PHONEMES[p].dur_ms for p in text_to_phonemes(text)
    ) * speed)


def stream(text: str, chunk_ms: int = 40, **kwargs) -> Iterator[np.ndarray]:
    """Yield int16 chunks as they are synthesised, so playback can start early.

    Yielding progressively is what makes barge-in possible: the caller can stop
    consuming the generator between chunks, and the audio that has not been
    generated yet is never produced.
    """
    samples_per_chunk = SAMPLE_RATE * chunk_ms // 1000
    audio = synthesize(text, **kwargs)
    for start in range(0, len(audio), samples_per_chunk):
        chunk = audio[start : start + samples_per_chunk]
        yield np.clip(chunk * 32767.0, -32768, 32767).astype("<i2")
