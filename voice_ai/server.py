"""WebSocket server: one Session per connection, plus the static client.

The interesting logic lives in ``Session``, which is synchronous and returns
the messages to send. That keeps the protocol testable without a socket; the
asyncio shell below only moves bytes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import protocol, tts
from .asr import Recognizer, StreamingRecognizer
from .audio import FRAME_SAMPLES, pcm16_to_float
from .responder import Responder
from .turn import TurnMachine, TurnState
from .vad import Vad, VadConfig

ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = ROOT / "client"


@dataclass
class Outbound:
    kind: str  # "json" | "audio"
    payload: dict | bytes
    delay_ms: int = 0


@dataclass
class Timing:
    last_speech_at: float = 0.0
    speech_end_at: float = 0.0
    asr_ms: float = 0.0
    respond_ms: float = 0.0
    tts_ms: float = 0.0
    first_audio_at: float = 0.0


class Session:
    """One conversation: VAD -> streaming ASR -> turn machine -> reply -> TTS."""

    def __init__(
        self,
        recognizer: Recognizer | None = None,
        vad_config: VadConfig | None = None,
        responder: Responder | None = None,
        chunk_ms: int = 40,
        clock=time.monotonic,
    ) -> None:
        self.vad = Vad(vad_config)
        self.streaming = StreamingRecognizer(recognizer)
        self.machine = TurnMachine()
        self.responder = responder or Responder()
        self.chunk_ms = chunk_ms
        self.clock = clock
        self.audio_queue: deque[tuple[int, bytes]] = deque()
        self.timing = Timing()
        self._preroll: deque[np.ndarray] = deque(maxlen=4)
        self._last_partial = ""

    # ---- outbound -----------------------------------------------------
    def _event(self, kind: str, **payload) -> Outbound:
        payload["type"] = kind
        return Outbound(kind="json", payload=payload)

    def pop_audio(self) -> tuple[int, bytes] | None:
        """Next chunk of the current reply, or None when there is nothing to play."""
        if not self.audio_queue:
            return None
        turn, pcm = self.audio_queue[0]
        if turn != self.machine.turn:
            self.audio_queue.clear()  # a reply the user already interrupted
            return None
        self.audio_queue.popleft()
        return turn, pcm

    # ---- inbound ------------------------------------------------------
    def feed(self, data: bytes) -> list[Outbound]:
        out: list[Outbound] = []
        samples = pcm16_to_float(data)
        for start in range(0, len(samples) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            out.extend(self._feed_frame(samples[start : start + FRAME_SAMPLES]))
        return out

    def _feed_frame(self, frame: np.ndarray) -> list[Outbound]:
        out: list[Outbound] = []
        event = self.vad.process(frame)
        if event.kind in ("speech", "speech_start"):
            self.timing.last_speech_at = self.clock()

        if event.kind == "speech_start":
            self._preroll.append(frame)
            for action in self.machine.handle("speech_start"):
                out.extend(self._apply(action))
            self.streaming.reset()
            for preroll in self._preroll:
                self.streaming.push(preroll)
            self._preroll.clear()
            self._last_partial = ""
        elif event.kind == "speech":
            if self.vad.in_speech:
                self.streaming.push(frame)
                partial = self.streaming.partial
                if partial and partial != self._last_partial:
                    self._last_partial = partial
                    out.append(self._event("partial", text=partial, turn=self.machine.turn))
        elif event.kind == "speech_end":
            out.extend(self._end_of_speech(event.reason))
        else:
            self._preroll.append(frame)
        return out

    def _end_of_speech(self, reason: str) -> list[Outbound]:
        out: list[Outbound] = []
        self.timing.speech_end_at = self.clock()
        t0 = self.clock()
        result = self.streaming.final()
        self.timing.asr_ms = (self.clock() - t0) * 1000

        for action in self.machine.handle("speech_end"):
            out.extend(self._apply(action))
        turn = self.machine.turn
        out.append(
            self._event(
                "final",
                text=result.text,
                command=result.command,
                known=result.known,
                cost=round(result.cost, 3),
                reason=reason,
                turn=turn,
            )
        )

        t0 = self.clock()
        reply = self.responder.respond(result.command)
        self.timing.respond_ms = (self.clock() - t0) * 1000

        if reply.action == "stop":
            for action in self.machine.handle("stop"):
                out.extend(self._apply(action))
            out.append(self._event("assistant_text", text=reply.text, turn=turn))
            return out

        for action in self.machine.handle("response_ready", turn=turn, text=reply.text):
            out.extend(self._apply(action))
        out.append(self._event("assistant_text", text=reply.text, turn=turn))

        t0 = self.clock()
        audio = tts.synthesize(reply.text)
        self.timing.tts_ms = (self.clock() - t0) * 1000
        samples_per_chunk = tts.SAMPLE_RATE * self.chunk_ms // 1000
        seq = 0
        for start in range(0, audio.size, samples_per_chunk):
            chunk = np.clip(audio[start : start + samples_per_chunk] * 32767.0, -32768, 32767)
            self.audio_queue.append((turn, protocol.pack_audio(turn, seq, chunk.astype("<i2").tobytes())))
            seq += 1

        self.timing.first_audio_at = self.clock()
        out.append(
            self._event(
                "timing",
                endpoint_ms=round((self.timing.speech_end_at - self.timing.last_speech_at) * 1000, 1),
                asr_ms=round(self.timing.asr_ms, 1),
                respond_ms=round(self.timing.respond_ms, 1),
                tts_ms=round(self.timing.tts_ms, 1),
                server_total_ms=round((self.timing.first_audio_at - self.timing.last_speech_at) * 1000, 1),
                chunks=seq,
                turn=turn,
            )
        )
        return out

    def _apply(self, action) -> list[Outbound]:
        out: list[Outbound] = []
        if action.kind in ("begin_capture", "request_response", "start_tts", "end_turn", "cancel_tts"):
            out.append(self._event("state", state=self.machine.state.value, turn=action.turn))
        if action.kind == "cancel_tts":
            self.audio_queue.clear()
            out.append(self._event("cancel", turn=action.turn))
        if action.kind == "cancel_response":
            out.append(self._event("cancel", turn=action.turn))
        if action.kind == "start_tts":
            pass
        return out


# ---------------------------------------------------------------- asyncio


def _content_type(path: Path) -> str:
    return {
        ".html": "text/html; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".wav": "audio/wav",
        ".png": "image/png",
        ".ico": "image/x-icon",
        ".md": "text/plain; charset=utf-8",
    }.get(path.suffix, "application/octet-stream")


def resolve_static(path: str) -> Path | None:
    """Map a URL path to a file under client/ or fixtures/, or None."""
    from urllib.parse import unquote

    clean = unquote(path.split("?", 1)[0]).lstrip("/")
    if clean in ("", "/"):
        clean = "index.html"
    roots = {"client": CLIENT_DIR.resolve(), "fixtures": (ROOT / "fixtures").resolve()}
    candidates = [clean]
    if clean.startswith("fixtures/"):
        candidates.append(clean[len("fixtures/"):])
    for name, root in roots.items():
        for relative in candidates:
            candidate = (root / relative).resolve()
            if candidate.is_file() and root in candidate.parents:
                return candidate
    return None


async def handler(ws, release_ms: int = 700) -> None:
    session = Session(vad_config=VadConfig(release_ms=release_ms))

    async def playback() -> None:
        while True:
            item = session.pop_audio()
            if item is None:
                await asyncio.sleep(0.005)
                continue
            _, pcm = item
            await ws.send(pcm)
            await asyncio.sleep(session.chunk_ms / 1000)

    player = asyncio.create_task(playback())
    try:
        async for message in ws:
            if isinstance(message, bytes):
                for out in session.feed(message):
                    await ws.send(json.dumps(out.payload))
            else:
                try:
                    control = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if control.get("type") == "reset":
                    session.machine.handle("reset")
                    session.streaming.reset()
                    session.vad.reset()
                    session.audio_queue.clear()
                    await ws.send(json.dumps({"type": "state", "state": TurnState.IDLE.value}))
    finally:
        player.cancel()


async def serve(host: str = "127.0.0.1", port: int = 8765, release_ms: int = 700) -> None:
    from websockets.asyncio.server import serve as ws_serve
    from websockets.http11 import Response
    from websockets.datastructures import Headers

    def process_request(connection, request):
        path = request.path
        if path.startswith("/ws"):
            return None
        file = resolve_static(path)
        if file is None:
            return connection.respond(404, "not found\n")
        body = file.read_bytes()
        return Response(200, "OK", Headers({
            "Content-Type": _content_type(file),
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
        }), body)

    async def bound(ws):
        await handler(ws, release_ms=release_ms)

    async with ws_serve(bound, host, port, process_request=process_request) as server:
        print(f"voice-ai listening on http://{host}:{port}  (client: /  socket: /ws)")
        await asyncio.Future()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the streaming voice assistant demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--release-ms",
        type=int,
        default=700,
        help="silence before an utterance is treated as finished; lower is snappier and cuts people off sooner",
    )
    args = parser.parse_args(argv)
    try:
        asyncio.run(serve(args.host, args.port, release_ms=args.release_ms))
    except KeyboardInterrupt:
        print("bye")


if __name__ == "__main__":
    main()
