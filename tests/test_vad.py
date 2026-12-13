import numpy as np
import pytest

from voice_ai.vad import Vad, VadConfig, segments
from tests.conftest import load_wav


def test_single_utterance_is_one_segment():
    found = segments(load_wav("speech.wav"))
    assert len(found) == 1
    start, end = found[0]
    assert 450 < start < 650  # speech starts at 500 ms in the fixture
    assert 1800 < end < 2100  # last speech frame plus the 700 ms release window


def test_mid_sentence_pause_does_not_split_the_turn():
    """The whole point of a 700 ms release window: 320 ms of quiet is not the end."""
    found = segments(load_wav("pause.wav"))
    assert len(found) == 1


def test_long_pause_splits_into_two_turns():
    found = segments(load_wav("long_pause.wav"))
    assert len(found) == 2
    assert found[1][0] - found[0][1] > 200


def test_silence_and_noise_produce_no_segments():
    assert segments(load_wav("silence.wav")) == []
    assert segments(load_wav("noise.wav")) == []


def test_quiet_speech_is_still_detected():
    assert len(segments(load_wav("quiet.wav"))) == 1


def test_noise_floor_adapts_to_a_hum():
    """A steady hum raises the floor instead of being reported as speech."""
    rng = np.random.default_rng(2)
    hum = (rng.normal(0, 0.002, 16000) + 0.003 * np.sin(2 * np.pi * 120 * np.arange(16000) / 16000)).astype(np.float32)
    vad = Vad()
    events = [vad.process(hum[i : i + 320]) for i in range(0, 16000, 320)]
    kinds = [e.kind for e in events]
    assert "speech_start" not in kinds
    assert vad.noise_db > -62  # the floor moved up towards the hum


def test_release_window_below_100ms_is_refused():
    with pytest.raises(ValueError):
        VadConfig(release_ms=50)


def test_onset_needs_consecutive_frames():
    """A single loud frame is a click, not a word."""
    vad = Vad()
    click = np.concatenate([np.zeros(320, np.float32), np.full(320, 0.6, np.float32), np.zeros(640, np.float32)])
    kinds = [vad.process(click[i : i + 320]).kind for i in range(0, click.size, 320)]
    assert "speech_start" not in kinds


def test_max_utterance_is_capped():
    vad = Vad(VadConfig(max_utterance_ms=400, release_ms=100))
    loud = np.full(320, 0.3, np.float32)
    ends = [vad.process(loud) for _ in range(40)]
    assert any(e.kind == "speech_end" and e.reason == "max_duration" for e in ends)
