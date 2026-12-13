import numpy as np

from voice_ai.asr import COMMANDS, Recognizer, StreamingRecognizer
from tests.conftest import load_wav


def test_recognises_the_fixture(recognizer):
    result = recognizer.decode(load_wav("speech.wav"))
    assert result.command == "what is the weather"
    assert result.known


def test_every_command_round_trips(recognizer):
    from voice_ai import tts

    for command in COMMANDS:
        assert recognizer.decode(tts.synthesize(command)).command == command


def test_silence_is_not_a_command(recognizer):
    assert recognizer.decode(load_wav("silence.wav")).command == ""


def test_out_of_set_sentence_is_rejected(recognizer):
    from voice_ai import tts

    result = recognizer.decode(tts.synthesize("the microphone is on"))
    assert result.command == ""
    assert result.cost > recognizer.max_cost


def test_partial_transcript_is_monotone_and_a_prefix_of_the_final():
    """Partial transcripts may only grow, and must agree with the final decode."""
    streaming = StreamingRecognizer(update_every_ms=100)
    audio = load_wav("speech.wav")
    seen: list[str] = []
    for i in range(0, audio.size - 320 + 1, 320):
        partial = streaming.push(audio[i : i + 320])
        if partial is not None:
            seen.append(partial)
    final = streaming.final()
    assert seen, "expected at least one partial transcript"
    for earlier, later in zip(seen, seen[1:]):
        assert later.startswith(earlier), (earlier, later)
    assert final.text.startswith(seen[-1])


def test_partial_appears_before_the_utterance_ends():
    streaming = StreamingRecognizer(update_every_ms=100)
    audio = load_wav("speech.wav")
    first_partial_at = None
    for i in range(0, audio.size - 320 + 1, 320):
        if streaming.push(audio[i : i + 320]):
            first_partial_at = i
            break
    assert first_partial_at is not None
    assert first_partial_at < audio.size * 0.6, "a partial should land while the person is still talking"


def test_short_audio_is_ignored(recognizer):
    assert recognizer.decode(np.zeros(800, dtype=np.float32)).command == ""


def test_template_set_covers_both_speaking_rates(recognizer):
    from voice_ai.asr import DEFAULT_SPEEDS

    assert len(recognizer.templates) == len(COMMANDS) * len(DEFAULT_SPEEDS)
