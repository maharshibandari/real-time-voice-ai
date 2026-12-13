import numpy as np
import pytest

from voice_ai.audio import (
    FRAME_SAMPLES,
    float_to_pcm16,
    log_mel,
    pcm16_to_float,
    rms_db,
    trim_silence,
    zero_crossing_rate,
)


def test_frame_size_is_20ms_at_16k():
    assert FRAME_SAMPLES == 320


def test_pcm_roundtrip_keeps_samples():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.9, 0.9, 640).astype(np.float32)
    back = pcm16_to_float(float_to_pcm16(x))
    assert back.shape == x.shape
    assert np.max(np.abs(back - x)) < 1e-4


def test_pcm_rejects_odd_length():
    with pytest.raises(ValueError):
        pcm16_to_float(b"\x00\x01\x02")


def test_rms_db_is_relative_to_full_scale():
    assert rms_db(np.zeros(320, dtype=np.float32)) < -100
    assert -6.5 < rms_db(np.full(320, 0.5, dtype=np.float32)) < -5.5


def test_zero_crossing_rate_extremes():
    assert zero_crossing_rate(np.ones(320, dtype=np.float32)) == 0.0
    alternating = np.tile(np.array([-1.0, 1.0], dtype=np.float32), 160)
    assert zero_crossing_rate(alternating) == pytest.approx(1.0, abs=1e-3)


def test_log_mel_shape_and_finiteness(speech):
    mel = log_mel(speech)
    assert mel.shape[1] == 26
    assert mel.shape[0] == 1 + (speech.size - 400) // 160
    assert np.all(np.isfinite(mel))


def test_trim_silence_removes_padding(speech):
    padded = np.concatenate([np.zeros(16000, np.float32), speech, np.zeros(16000, np.float32)])
    trimmed = trim_silence(padded)
    assert trimmed.size < padded.size - 20000
    assert trim_silence(trimmed).size <= trimmed.size
    assert np.max(np.abs(trimmed)) > 0.1
