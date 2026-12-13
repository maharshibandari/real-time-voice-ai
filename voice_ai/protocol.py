"""Wire format for the browser client.

Client to server
    * binary: 16 kHz mono int16 little-endian PCM, 320 samples (20 ms) per
      frame. Any multiple of 2 bytes is accepted and sliced into frames.
    * text: JSON control messages, e.g. ``{"type": "reset"}``.

Server to client
    * text: JSON events - ``state``, ``partial``, ``final``,
      ``assistant_text``, ``cancel``, ``timing``, ``error``.
    * binary: one header followed by 16 kHz mono int16 PCM for one turn.

The header is ``<4sIIH``: magic ``b"VAI1"``, turn number, chunk sequence
number, sample rate. The turn number is how the browser knows that a chunk
belongs to a reply it has already cancelled.
"""

from __future__ import annotations

import struct

MAGIC = b"VAI1"
HEADER = struct.Struct("<4sIIH")
SAMPLE_RATE = 16000
FRAME_SAMPLES = 320


def pack_audio(turn: int, seq: int, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    return HEADER.pack(MAGIC, turn, seq, sample_rate) + pcm


def unpack_audio(data: bytes) -> tuple[int, int, int, bytes]:
    magic, turn, seq, sample_rate = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError("not a voice-ai audio frame")
    return turn, seq, sample_rate, data[HEADER.size :]
