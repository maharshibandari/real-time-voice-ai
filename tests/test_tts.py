import numpy as np
import pytest

from voice_ai import tts


def test_synthesis_is_deterministic():
    a = tts.synthesize("hello there")
    b = tts.synthesize("hello there")
    assert a.size == b.size
    assert np.array_equal(a, b)


def test_different_seeds_differ_but_keep_length():
    a = tts.synthesize("hello there", seed=1)
    b = tts.synthesize("hello there", seed=2)
    assert a.size == b.size
    assert not np.array_equal(a, b)


def test_longer_text_is_longer_audio():
    short = tts.synthesize("hello")
    long = tts.synthesize("hello there how are you")
    assert long.size > short.size


def test_audio_is_in_range_and_not_silent():
    audio = tts.synthesize("what time is it")
    assert audio.size > 0
    assert np.max(np.abs(audio)) <= 0.86
    assert np.sqrt(np.mean(audio ** 2)) > 0.01


def test_stream_reassembles_to_the_full_synthesis():
    full = tts.synthesize("thank you")
    chunks = list(tts.stream("thank you", chunk_ms=40))
    joined = np.concatenate([c.astype(np.int16) for c in chunks])
    assert chunks
    assert joined.size == full.size
    assert np.allclose(joined.astype(np.float32) / 32767.0, full, atol=2e-3)


def test_stream_yields_audio_before_the_sentence_is_finished():
    chunks = tts.stream("this is a longer sentence so that several chunks are produced", chunk_ms=40)
    first = next(chunks)
    assert first.size == 640


def test_lexicon_and_fallback_both_produce_phonemes():
    assert tts.word_to_phonemes("weather") == tts.LEXICON["weather"]
    unknown = tts.word_to_phonemes("zorbatrix")
    assert unknown and all(p in tts.PHONEMES for p in unknown)


def test_punctuation_becomes_pauses():
    phonemes = tts.text_to_phonemes("hello. what is it?")
    assert "||" in phonemes


def test_empty_text_is_silent_not_an_error():
    assert tts.synthesize("").size == 0
