"""PCM helpers and log-mel features.

Audio on the wire is 16 kHz mono signed 16-bit little-endian PCM, sent in
20 ms frames (320 samples), which is the only format the server accepts.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320


def pcm16_to_float(data: bytes) -> np.ndarray:
    """Decode little-endian int16 bytes to float32 in [-1, 1]."""
    if len(data) % 2:
        raise ValueError("PCM byte length must be a multiple of 2")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> bytes:
    """Encode float samples in [-1, 1] as little-endian int16 bytes."""
    clipped = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def frame_bytes(frame: np.ndarray) -> bytes:
    return float_to_pcm16(frame)


def rms_db(frame: np.ndarray) -> float:
    """Frame loudness in dBFS (0 dB is full scale)."""
    if frame.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
    return 20.0 * float(np.log10(rms + 1e-9))


def zero_crossing_rate(frame: np.ndarray) -> float:
    if frame.size < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.signbit(frame).astype(np.int8)))))


def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 26,
    fmin: float = 80.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1)."""
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * edges / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        left, centre, right = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        centre = max(centre, left + 1)
        right = max(right, centre + 1)
        for k in range(left, centre):
            fb[i, k] = (k - left) / (centre - left)
        for k in range(centre, right):
            fb[i, k] = (right - k) / (right - centre)
    return fb


_FB = mel_filterbank()
_WINDOW = np.hanning(400)


def log_mel(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    win: int = 400,
    hop: int = 160,
    n_fft: int = 512,
    fb: np.ndarray | None = None,
) -> np.ndarray:
    """Log-mel spectrogram, shape (frames, n_mels). 25 ms window, 10 ms hop."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    n_frames = 1 + (x.size - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2
    mel = power @ (fb if fb is not None else _FB).T
    return np.log(mel + 1e-10)


def normalise_mel(mel: np.ndarray) -> np.ndarray:
    """Per-utterance mean/variance normalisation, which removes gain differences."""
    return (mel - mel.mean()) / (mel.std() + 1e-6)


def trim_silence(audio: np.ndarray, rel_db: float = -35.0, frame: int = 160, margin: int = 2) -> np.ndarray:
    """Strip leading and trailing near-silence so DTW is not scored on padding.

    The VAD already decides where an utterance starts and stops, but its onset
    frames include a little of the room, and a frame or two of padding at either
    end is enough to move a distance-based decoder.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size < frame * 4:
        return audio
    n = audio.size // frame
    frames = audio[: n * frame].reshape(n, frame)
    levels = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    keep = np.where(levels > levels.max() + rel_db)[0]
    if keep.size == 0:
        return audio
    start = max(0, int(keep[0]) - margin)
    end = min(n, int(keep[-1]) + 1 + margin)
    return audio[start * frame : end * frame]
