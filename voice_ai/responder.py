"""The assistant's brain: a rule table, not a language model.

Twelve commands in, one reply out, plus a couple of real side effects (the
local clock, and a stop request). No network calls, no API key, no model
download. That is the point: the repo is about the audio path and the turn
machine, and the brain is deliberately the boring part.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty"]


def number_words(n: int) -> str:
    """0-59 as words, because the stand-in voice has no digits in its lexicon."""
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (" " + _ONES[ones] if ones else "")


@dataclass
class Reply:
    text: str
    action: str = ""  # "stop" | "repeat" | ""


class Responder:
    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self.clock = clock or datetime.now
        self.last_reply = ""

    def respond(self, command: str) -> Reply:
        handler = {
            "hello": lambda: Reply("Hello. I am a local voice assistant. Nothing you say leaves this machine."),
            "what is the weather": lambda: Reply(
                "I have no weather data. This demo does not call a weather service, so I will not guess."
            ),
            "what time is it": lambda: Reply(self._time_reply()),
            "what is your name": lambda: Reply("I am a small local voice assistant, running on this machine."),
            "thank you": lambda: Reply("You are welcome."),
            "stop": lambda: Reply("Okay. Stopping.", action="stop"),
            "repeat that please": lambda: self._repeat(),
            "say that again": lambda: self._repeat(),
            "help": lambda: Reply("Say hello, ask the time, ask the weather, or say stop."),
            "goodbye": lambda: Reply("Goodbye."),
            "how are you": lambda: Reply("I am running on the local server. I have no feelings, but the latency is good."),
            "what can you do": lambda: Reply("I can greet you, tell the local time, repeat myself, and stop. That is all."),
        }.get(command)
        reply = handler() if handler else Reply("Sorry. I did not catch that.")
        if reply.action != "repeat" and reply.text:
            self.last_reply = reply.text
        return reply

    def _time_reply(self) -> str:
        now = self.clock()
        return f"It is {number_words(now.hour)} {number_words(now.minute)} on this machine."

    def _repeat(self) -> Reply:
        if not self.last_reply:
            return Reply("I have not said anything yet.")
        return Reply(f"I said: {self.last_reply}")
