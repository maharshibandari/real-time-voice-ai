"""Report the stand-in recogniser's numbers, including the unflattering ones.

    python bench/recogniser_report.py

In-set: every command re-synthesised at three speaking rates and three noise
seeds. Out-of-set: twelve sentences built from the same vocabulary that are not
commands, at two rates and two seeds. Prints accuracy, the cost spread of both
sets, and how many utterances land on the wrong side of the threshold.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from voice_ai import tts  # noqa: E402
from voice_ai.asr import COMMANDS, Recognizer  # noqa: E402

OUT_OF_SET = [
    "please repeat the weather",
    "warm cold clear today",
    "the microphone is on",
    "your name is not here",
    "i know the time",
    "listen to me now",
    "one two three four five",
    "stop the server please",
    "hello there how are you",
    "thank you for the help",
    "what is the time now",
    "say it again please",
]


def main() -> int:
    recognizer = Recognizer()
    in_costs, out_costs = [], []
    correct = total = 0
    for speed in (0.9, 1.0, 1.1):
        for seed in (11, 23, 31):
            for command in COMMANDS:
                audio = tts.synthesize(command, speed=speed, seed=seed)
                result = recognizer.decode(audio)
                total += 1
                correct += result.command == command
                in_costs.append(result.cost)
    for speed in (0.95, 1.05):
        for seed in (41, 53):
            for sentence in OUT_OF_SET:
                audio = tts.synthesize(sentence, speed=speed, seed=seed)
                out_costs.append(recognizer.decode(audio).cost)

    rejected = sum(c > recognizer.max_cost for c in in_costs)
    accepted = sum(c <= recognizer.max_cost for c in out_costs)
    print(f"in-set utterances      : {len(in_costs)}  ({len(COMMANDS)} commands x 3 rates x 3 seeds)")
    print(f"out-of-set utterances  : {len(out_costs)}  ({len(OUT_OF_SET)} sentences x 2 rates x 2 seeds)")
    print(f"command accuracy       : {correct}/{total} = {correct / total:.3f}")
    print(f"in-set cost            : min {min(in_costs):.2f}  mean {np.mean(in_costs):.2f}  max {max(in_costs):.2f}")
    print(f"out-of-set cost        : min {min(out_costs):.2f}  mean {np.mean(out_costs):.2f}  max {max(out_costs):.2f}")
    print(f"threshold              : {recognizer.max_cost:.2f}")
    print(f"in-set rejected        : {rejected}/{len(in_costs)}")
    print(f"out-of-set accepted    : {accepted}/{len(out_costs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
