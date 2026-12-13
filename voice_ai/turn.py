"""The turn state machine.

Every event the pipeline can produce goes through ``TurnMachine.handle`` and
comes back as a list of actions. The machine is the only place that decides
who is allowed to speak, which is what makes barge-in correct rather than
lucky: an action and an audio chunk both carry the turn they belong to, and
anything from an older turn is dropped.

States and the events that move between them:

    IDLE / LISTENING --speech_start--> USER_SPEAKING   (turn += 1)
    USER_SPEAKING    --speech_end----> THINKING        (request_response)
    THINKING         --response_ready-> SPEAKING       (start_tts)
    THINKING         --speech_start--> USER_SPEAKING   (cancel_response, turn += 1)
    SPEAKING         --speech_start--> USER_SPEAKING   (cancel_tts, turn += 1)  <- barge-in
    SPEAKING         --tts_done------> LISTENING       (end_turn)

``speech_end`` with an empty transcript goes straight back to LISTENING.
Any event carrying a stale turn produces ``drop_stale`` and changes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TurnState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    THINKING = "thinking"
    SPEAKING = "speaking"


@dataclass(frozen=True)
class Action:
    kind: str
    turn: int
    text: str = ""


class TurnMachine:
    def __init__(self) -> None:
        self.state = TurnState.IDLE
        self.turn = 0
        self.history: list[tuple[str, TurnState]] = []

    def _emit(self, kind: str, text: str = "", turn: int | None = None) -> list[Action]:
        return [Action(kind=kind, turn=self.turn if turn is None else turn, text=text)]

    def handle(self, event: str, turn: int | None = None, text: str = "") -> list[Action]:
        if turn is not None and turn != self.turn:
            self.history.append((event, self.state))
            return self._emit("drop_stale", turn=turn)

        actions: list[Action] = []
        if event == "speech_start":
            if self.state in (TurnState.IDLE, TurnState.LISTENING):
                self.turn += 1
                self.state = TurnState.USER_SPEAKING
                actions = self._emit("begin_capture")
            elif self.state == TurnState.THINKING:
                old = self.turn
                self.turn += 1
                self.state = TurnState.USER_SPEAKING
                actions = [Action("cancel_response", old), Action("begin_capture", self.turn)]
            elif self.state == TurnState.SPEAKING:
                old = self.turn
                self.turn += 1
                self.state = TurnState.USER_SPEAKING
                actions = [Action("cancel_tts", old), Action("begin_capture", self.turn)]
            # Already USER_SPEAKING: a second onset inside one utterance is noise.

        elif event == "speech_end":
            if self.state == TurnState.USER_SPEAKING:
                self.state = TurnState.THINKING
                actions = self._emit("request_response")

        elif event == "response_ready":
            if self.state == TurnState.THINKING:
                self.state = TurnState.SPEAKING
                actions = self._emit("start_tts", text=text)

        elif event == "empty_transcript":
            if self.state == TurnState.THINKING:
                self.state = TurnState.LISTENING
                actions = self._emit("end_turn")

        elif event == "tts_done":
            if self.state == TurnState.SPEAKING:
                self.state = TurnState.LISTENING
                actions = self._emit("end_turn")

        elif event == "stop":
            if self.state == TurnState.SPEAKING:
                actions = self._emit("cancel_tts")
            self.state = TurnState.LISTENING

        elif event == "reset":
            self.state = TurnState.IDLE

        else:
            raise ValueError(f"unknown event {event!r}")

        self.history.append((event, self.state))
        return actions
