import pytest

from voice_ai.turn import TurnMachine, TurnState


def test_happy_path_walks_through_every_state():
    machine = TurnMachine()
    assert machine.state is TurnState.IDLE
    machine.handle("speech_start")
    assert machine.state is TurnState.USER_SPEAKING
    machine.handle("speech_end")
    assert machine.state is TurnState.THINKING
    machine.handle("response_ready", text="hi")
    assert machine.state is TurnState.SPEAKING
    machine.handle("tts_done")
    assert machine.state is TurnState.LISTENING


def test_duplicate_onset_inside_one_utterance_is_ignored():
    machine = TurnMachine()
    first = machine.handle("speech_start")
    second = machine.handle("speech_start")
    assert first and second == []
    assert machine.turn == 1


def test_barge_in_cancels_the_reply_and_starts_a_new_turn():
    machine = TurnMachine()
    machine.handle("speech_start")
    machine.handle("speech_end")
    machine.handle("response_ready", text="a long answer")
    actions = machine.handle("speech_start")
    assert [a.kind for a in actions] == ["cancel_tts", "begin_capture"]
    assert actions[0].turn == 1
    assert actions[1].turn == 2
    assert machine.turn == 2
    assert machine.state is TurnState.USER_SPEAKING


def test_talking_over_the_thinking_state_cancels_the_pending_reply():
    machine = TurnMachine()
    machine.handle("speech_start")
    machine.handle("speech_end")
    actions = machine.handle("speech_start")
    assert [a.kind for a in actions] == ["cancel_response", "begin_capture"]


def test_stale_events_are_dropped():
    machine = TurnMachine()
    machine.handle("speech_start")  # turn 1
    machine.handle("speech_end")
    machine.handle("speech_start")  # barge-in, now turn 2
    actions = machine.handle("tts_done", turn=1)
    assert [a.kind for a in actions] == ["drop_stale"]
    assert machine.state is TurnState.USER_SPEAKING


def test_empty_transcript_returns_to_listening():
    machine = TurnMachine()
    machine.handle("speech_start")
    machine.handle("speech_end")
    actions = machine.handle("empty_transcript")
    assert [a.kind for a in actions] == ["end_turn"]
    assert machine.state is TurnState.LISTENING


def test_stop_while_speaking_cancels_audio():
    machine = TurnMachine()
    machine.handle("speech_start")
    machine.handle("speech_end")
    machine.handle("response_ready", text="hi")
    actions = machine.handle("stop")
    assert [a.kind for a in actions] == ["cancel_tts"]
    assert machine.state is TurnState.LISTENING


def test_unknown_event_raises():
    with pytest.raises(ValueError):
        TurnMachine().handle("teleport")


def test_history_records_every_transition():
    machine = TurnMachine()
    machine.handle("speech_start")
    machine.handle("speech_end")
    assert [event for event, _ in machine.history] == ["speech_start", "speech_end"]
