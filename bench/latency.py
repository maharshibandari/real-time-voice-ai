"""Measure end-of-speech to first-audio-out over a real WebSocket session.

    python bench/latency.py --trials 5

Starts the server on a free port, then for each trial opens a fresh socket,
streams a committed WAV fixture in 20 ms frames in real time (exactly what the
browser does), and measures the wall time from the last speech frame sent to
the first binary audio frame received. The trailing silence in the fixture is
not counted as speech, which is what makes the number comparable to "how long
after I stop talking does the assistant start talking".

Also prints the server's own breakdown of that gap.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402

FRAME_SAMPLES = 320
FRAME_MS = 20


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, "fixtures are 16 kHz mono"
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data


def last_speech_frame(samples: np.ndarray, threshold_db: float = -45.0) -> int:
    """Index of the last frame that is loud enough to be speech."""
    n = samples.size // FRAME_SAMPLES
    frames = samples[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES).astype(np.float32) / 32768.0
    levels = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    loud = np.where(levels > threshold_db)[0]
    return int(loud[-1]) if loud.size else n - 1


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def wait_for_server(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            await writer.wait_closed()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise RuntimeError("server did not start")


async def one_trial(port: int, samples: np.ndarray, stop_frame: int) -> dict:
    uri = f"ws://127.0.0.1:{port}/ws"
    result: dict = {}
    first_audio: asyncio.Future = asyncio.get_event_loop().create_future()
    timing: asyncio.Future = asyncio.get_event_loop().create_future()

    async with connect(uri, max_size=None) as ws:
        async def receiver() -> None:
            async for message in ws:
                if isinstance(message, bytes):
                    if not first_audio.done():
                        first_audio.set_result(time.perf_counter())
                    return
                event = json.loads(message)
                if event.get("type") == "timing" and not timing.done():
                    timing.set_result(event)

        recv_task = asyncio.create_task(receiver())
        frames = samples[: (samples.size // FRAME_SAMPLES) * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES)
        last_speech_sent = 0.0
        for index, frame in enumerate(frames):
            await ws.send(frame.astype("<i2").tobytes())
            if index == stop_frame:
                last_speech_sent = time.perf_counter()
            await asyncio.sleep(FRAME_MS / 1000)
        if not last_speech_sent:
            last_speech_sent = time.perf_counter()

        done, _ = await asyncio.wait(
            {recv_task, timing}, timeout=10.0, return_when=asyncio.FIRST_COMPLETED
        )
        if first_audio.done():
            result["eos_to_first_audio_ms"] = (first_audio.result() - last_speech_sent) * 1000
        if timing.done():
            result.update({f"server_{k}": v for k, v in timing.result().items() if k != "type"})
        recv_task.cancel()
        try:
            await ws.send(json.dumps({"type": "reset"}))
        except Exception:
            pass
    if "eos_to_first_audio_ms" not in result:
        raise RuntimeError("no audio came back")
    return result


def summarise(values: list[float]) -> str:
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]
    return f"median {statistics.median(values):6.1f} ms   p90 {p90:6.1f} ms   min {ordered[0]:6.1f}   max {ordered[-1]:6.1f}"


async def main_async(args: argparse.Namespace) -> int:
    fixture = ROOT / args.fixture
    samples = read_wav(fixture)
    stop_frame = last_speech_frame(samples)

    port = free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "voice_ai.server", "--port", str(port), "--release-ms", str(args.release_ms)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        await wait_for_server(port)
        await asyncio.sleep(0.3)  # let the recogniser templates build once
        trials = []
        for i in range(args.trials):
            trials.append(await one_trial(port, samples, stop_frame))
            print(f"  trial {i + 1}: {trials[-1]['eos_to_first_audio_ms']:.1f} ms", flush=True)
            await asyncio.sleep(0.3)
    finally:
        server.terminate()
        server.wait(timeout=10)

    e2e = [t["eos_to_first_audio_ms"] for t in trials]
    print()
    print(f"fixture: {fixture.relative_to(ROOT)}   trials: {len(trials)}   release window: {args.release_ms} ms")
    print(f"end of speech -> first audio out : {summarise(e2e)}")
    for key in ("server_endpoint_ms", "server_asr_ms", "server_respond_ms", "server_tts_ms"):
        values = [t[key] for t in trials if key in t]
        if values:
            print(f"  {key[7:]:<12}: {summarise(values)}")
    if args.json:
        print(json.dumps({"trials": trials, "median_ms": statistics.median(e2e)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--fixture", default="fixtures/demo-weather.wav")
    parser.add_argument("--release-ms", type=int, default=700, help="server VAD release window")
    parser.add_argument("--json", action="store_true")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
