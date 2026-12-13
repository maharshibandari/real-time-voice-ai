# real-time-voice-ai

A streaming voice assistant that runs on a laptop CPU with no API key, no
hosted speech service and no model download: audio goes up a WebSocket in 20 ms
frames, voice activity detection decides when you have finished a sentence,
partial transcripts appear while you are still talking, and speaking over the
assistant stops it mid-word.

The interesting part is the pipeline, not the vocabulary. The recogniser and the
voice are small deterministic stand-ins (explained below, in detail), so the
whole thing runs on a bare machine and the streaming behaviour can be tested
with committed audio fixtures instead of a microphone.

![A real session in the browser client: the demo clip streamed through the same
socket the microphone uses, transcribed as "what is the weather", answered, with
the latency breakdown underneath](docs/session.png)

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m voice_ai.server            # http://127.0.0.1:8765
```

Open <http://127.0.0.1:8765>, click **Start microphone** and say one of the
twelve commands ("what is the weather", "what time is it", "hello", "help", ...).
No microphone? **Play demo clip** streams a committed WAV through the same
WebSocket, which is how the screenshot above was taken.

```bash
pytest -q                            # 44 tests, ~4 s
python bench/recogniser_report.py    # accuracy and cost spread of the stand-in recogniser
python bench/latency.py --trials 5   # end of speech -> first audio out
```

## What is real, and what is a stand-in

| Part | Status |
| --- | --- |
| Transport | **Real.** One WebSocket, 16 kHz mono PCM in 320-sample frames, header-framed audio back. `voice_ai/protocol.py`, `PROTOCOL.md`. |
| Voice activity detection | **Real algorithm.** Energy threshold over an adaptive noise floor, 3-frame onset, 700 ms release window, minimum 120 ms of speech, 15 s cap. Tested against six committed fixtures including a 320 ms mid-sentence pause. |
| Streaming partials | **Real behaviour.** The transcript grows every 250 ms while the person speaks and never goes backwards. |
| Turn state machine | **Real.** Five states, explicit transition table, turn numbers on every action, stale events dropped. This is what makes barge-in correct. |
| Barge-in | **Real.** Speech during a reply cancels the queued audio, sends `cancel`, and starts a new turn; the browser also stops scheduled buffers. |
| Recogniser | **Stand-in.** DTW template matching over 12 command sentences synthesised by this repo's own voice. Closed set, 23-word vocabulary. It will not understand a human. |
| Voice | **Stand-in.** A formant synthesiser written in numpy: three resonators, phoneme table, letter-to-sound rules. It sounds like a robot and is not a neural TTS. |
| The brain | **Not a model.** A rule table with twelve entries, plus the local clock. |
| Optional real model | `voice_ai/backends.py` has a Vosk adapter behind the same interface. **It was not exercised here** (no Vosk model on the build machine) and none of the numbers below come from it. |

## How a turn flows

```
microphone -> 20 ms PCM frames -> Vad -> StreamingRecognizer -> TurnMachine -> Responder -> TTS chunks
                (websocket)        |          (partials)            |          (rule table)      |
                                   +-- speech_start / speech_end ---+                           |
                                                       state events ------------------------> browser
```

`voice_ai/vad.py` decides *when*; `voice_ai/asr.py` decides *what*;
`voice_ai/turn.py` decides *who may speak*; `voice_ai/server.py` moves bytes.
The turn machine is the only component allowed to change state, and every action
it emits carries the turn it belongs to, so a reply that the user already
interrupted can be dropped instead of leaking out of the speaker.

States: `idle -> user_speaking -> thinking -> speaking -> listening`, with two
escape hatches that matter: talking while `thinking` cancels the pending reply,
and talking while `speaking` is barge-in.

## Latency: end of speech to first audio out

Measured on one vCPU (1 GB RAM), localhost, over a real WebSocket, streaming a
committed WAV in real time:

```bash
python bench/latency.py --trials 5
```

```
fixture: fixtures/demo-weather.wav   trials: 5   release window: 700 ms
end of speech -> first audio out : median  828.0 ms   p90  855.7 ms   min  826.1   max  855.7
  endpoint_ms : median  711.1 ms   p90  718.9 ms
  asr_ms      : median   56.1 ms   p90   75.0 ms
  respond_ms  : median    0.0 ms   p90    0.0 ms
  tts_ms      : median   59.0 ms   p90   60.7 ms
```

Read that honestly: **86% of the delay is waiting to be sure the sentence is
over**, not computing. The recogniser and the voice together cost about 115 ms.
That is the real trade-off in a streaming assistant, and it is a setting, not a
law:

| VAD release window | median end of speech -> first audio | cost |
| --- | --- | --- |
| 400 ms | 534 ms | a 500 ms pause between clauses splits the turn in two |
| **700 ms (default)** | **828 ms** | survives the 320 ms pause fixture; still cuts off someone who thinks for a second |
| 900 ms | 1048 ms | safer, and you feel every one of those milliseconds |

Reproduce any row with `python bench/latency.py --trials 3 --release-ms 400`.

## The recogniser, including the unflattering part

```bash
python bench/recogniser_report.py
```

```
in-set utterances      : 108  (12 commands x 3 rates x 3 seeds)
out-of-set utterances  : 48  (12 sentences x 2 rates x 2 seeds)
command accuracy       : 108/108 = 1.000
in-set cost            : min 0.08  mean 1.10  max 1.61
out-of-set cost        : min 1.76  mean 2.11  max 2.31
threshold              : 1.70
in-set rejected        : 0/108
out-of-set accepted    : 0/48
```

That 1.000 is not a speech recognition result. The test utterances are made by
the same synthesiser that made the templates, at three speaking rates and three
noise seeds, so the number measures the plumbing (features, DTW, thresholding,
turn wiring), not the ability to understand a person. With a single template per
command the separation collapsed (in-set max 1.74 against out-of-set min 1.78,
which is no separation at all); two templates per command, at 0.92x and 1.08x
speaking rate, are what opened the gap the threshold sits in. A different
speaker, a different microphone, or a sentence that is nearly a command will fall
on the wrong side of that 0.15-wide gap.

## What the tests actually cover

44 tests, no network, no microphone, no model download:

- `tests/test_vad.py` - six committed WAV fixtures: speech, a 320 ms
  mid-sentence pause (must stay one turn), a 1 s pause (must split), silence,
  low-level noise, speech at 0.15 gain. Plus noise-floor adaptation, onset
  debouncing, the max-utterance cap and the refusal of a release window under
  100 ms.
- `tests/test_turn.py` - the transition table, duplicate onsets, barge-in,
  talking over `thinking`, stale-turn drops, stop, empty transcript.
- `tests/test_asr.py` - every command round-trips, silence and an out-of-set
  sentence are rejected, partials are monotone and are a prefix of the final
  decode, and the first partial lands before the utterance ends.
- `tests/test_session.py` - one full turn through `Session`: event order, the
  reply text, the timing breakdown, the audio header, barge-in clearing queued
  audio, and a stale turn being refused.
- `tests/test_server_ws.py` - a real WebSocket round trip, static-file
  resolution and path traversal, and the optional backend failing loudly when
  its extra is missing.
- `tests/test_tts.py`, `tests/test_audio.py`, `tests/test_protocol.py`,
  `tests/test_responder.py` - determinism, chunk reassembly, PCM round trips,
  log-mel shapes, frame headers, clock formatting.

CI runs the same suite on Python 3.10 and 3.12.

## What this does not do

- **It does not understand speech.** Twelve commands, closed set. Anything else
  gets "Sorry. I did not catch that." - and, because the cost threshold is thin,
  sometimes something worse: a confident answer to a sentence it misheard.
- **It has never heard a human voice.** Every WAV in the repo is synthesised by
  `scripts/make_fixtures.py`. Recognition of a real microphone is untested and
  will very likely fail.
- **Barge-in is tested as a protocol and state-machine property**, over a real
  socket, but not with a person speaking over a speaker. Browser echo
  cancellation is on; there is no server-side AEC.
- **One user, no auth, no TLS.** The server binds to 127.0.0.1 and holds one
  session per socket.
- **Latency is localhost latency** on one vCPU. Add network and a real acoustic
  model and the 115 ms of compute grows; the 700 ms endpoint wait does not
  change.
- **No LLM.** The reply is chosen by a rule table, so the demo cannot answer
  anything the table does not cover.

## Layout

```
voice_ai/audio.py       PCM, RMS, log-mel filterbank, silence trimming
voice_ai/vad.py         frame-by-frame VAD with an adaptive noise floor
voice_ai/asr.py         DTW command recogniser, streaming partials
voice_ai/tts.py         formant synthesiser, streamed in 40 ms chunks
voice_ai/responder.py   twelve-entry rule table, local clock
voice_ai/turn.py        the turn state machine
voice_ai/server.py      Session (sync, testable) + asyncio WebSocket shell
voice_ai/protocol.py    audio frame header
client/                 browser client: worklet capture, playback, demo clips
bench/latency.py        end-of-speech to first-audio measurement
bench/recogniser_report.py  accuracy and cost spread of the stand-in
scripts/make_fixtures.py    regenerates every committed WAV
scripts/screenshot.py       regenerates docs/session.png with headless Chrome
fixtures/, tests/fixtures/  committed 16 kHz mono WAVs
```

## Licence

MIT. See `LICENSE`.
