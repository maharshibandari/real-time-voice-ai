# Wire protocol

One WebSocket carries everything: microphone audio up, assistant audio and
events down. The server also serves the static client on the same port.

## Client to server

| Frame | Meaning |
| --- | --- |
| binary | 16 kHz mono signed 16-bit little-endian PCM. Send 320 samples (20 ms) at a time; the server slices anything that is a multiple of 2 bytes. |
| text `{"type":"reset"}` | Stop the current reply, clear the VAD and the transcript. |

## Server to client

### Events (text, JSON)

| `type` | Fields | When |
| --- | --- | --- |
| `state` | `state`, `turn` | Every turn-machine transition: `user_speaking`, `thinking`, `speaking`, `listening`. |
| `partial` | `text`, `turn` | A partial transcript that has grown. Never shrinks. |
| `final` | `text`, `command`, `known`, `cost`, `reason`, `turn` | The utterance ended. `reason` is `silence` or `max_duration`. |
| `assistant_text` | `text`, `turn` | What the assistant is about to say. |
| `cancel` | `turn` | The reply for `turn` is dead: the user started speaking. Drop any buffered audio. |
| `timing` | `endpoint_ms`, `asr_ms`, `respond_ms`, `tts_ms`, `server_total_ms`, `chunks`, `turn` | The latency budget for the turn that just finished. |
| `error` | `message` | Reserved; the server currently only closes the socket on protocol errors. |

### Audio (binary)

```
offset 0  4 bytes   magic "VAI1"
offset 4  4 bytes   turn   (uint32, little endian)
offset 8  4 bytes   seq    (uint32, little endian)
offset 12 2 bytes   sample rate (uint16, little endian, 16000)
offset 14 ...       PCM, 16-bit little endian mono
```

Chunks are paced at real time (40 ms of audio every 40 ms). A chunk whose
`turn` is older than the last `cancel` must be dropped: that is how the browser
knows a reply it interrupted is not going to leak out of the speaker.
