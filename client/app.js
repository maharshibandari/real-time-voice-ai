// Browser side of the protocol in voice_ai/protocol.py.
// Mic audio -> 20 ms int16 frames -> /ws; server sends JSON events plus
// header-prefixed PCM chunks that are scheduled back to back.

const els = {
  state: document.getElementById('state'),
  partial: document.getElementById('partial'),
  final: document.getElementById('final'),
  finalMeta: document.getElementById('finalMeta'),
  reply: document.getElementById('reply'),
  timing: document.getElementById('timing'),
  log: document.getElementById('log'),
  mic: document.getElementById('mic'),
};

const MAGIC = 'VAI1';
const HEADER_BYTES = 14;
const FRAME_SAMPLES = 320;
const FRAME_MS = 20;

let ws = null;
let audioCtx = null;
let playbackCtx = null;
let micNodes = null;
let playing = new Set();
let nextStart = 0;
let currentTurn = 0;
let demoRunning = false;

function log(message) {
  const li = document.createElement('li');
  const time = new Date().toLocaleTimeString();
  li.innerHTML = `<span>${time}</span> ${message}`;
  els.log.prepend(li);
  while (els.log.children.length > 40) els.log.lastChild.remove();
}

function setState(name) {
  els.state.textContent = name;
  els.state.className = `badge ${name}`;
}

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    setState('idle');
    log('socket open');
    const params = new URLSearchParams(location.search);
    if (params.has('demo')) {
      const which = params.get('demo') === 'time' ? 'demo-time' : 'demo-weather';
      setTimeout(() => playDemoClip(which), 400);
    }
    if (params.has('autostart')) startMic();
  };
  ws.onclose = () => {
    setState('disconnected');
    log('socket closed');
  };
  ws.onmessage = (event) => {
    if (typeof event.data === 'string') handleEvent(JSON.parse(event.data));
    else playChunk(event.data);
  };
}

function handleEvent(msg) {
  switch (msg.type) {
    case 'state':
      setState(msg.state);
      log(`state -> ${msg.state} (turn ${msg.turn})`);
      break;
    case 'partial':
      els.partial.textContent = msg.text;
      break;
    case 'final':
      els.final.textContent = msg.text || '(nothing recognised)';
      els.partial.textContent = '';
      els.finalMeta.textContent =
        `command: ${msg.command || 'none'} · cost ${msg.cost} · ended by ${msg.reason}`;
      log(`final: "${msg.text}" command=${msg.command || 'none'} cost=${msg.cost}`);
      break;
    case 'assistant_text':
      els.reply.textContent = msg.text;
      break;
    case 'timing':
      els.timing.textContent =
        `endpoint ${msg.endpoint_ms} ms · asr ${msg.asr_ms} ms · reply ${msg.respond_ms} ms · ` +
        `voice ${msg.tts_ms} ms · first audio ${msg.server_total_ms} ms · ${msg.chunks} chunks`;
      log(`timing: endpoint ${msg.endpoint_ms} ms, first audio ${msg.server_total_ms} ms after last speech`);
      break;
    case 'cancel':
      stopPlayback();
      log(`cancel: interrupted turn ${msg.turn}`);
      break;
    case 'error':
      log(`error: ${msg.message}`);
      break;
    default:
      log(`event: ${msg.type}`);
  }
}

function playChunk(buffer) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== MAGIC) return;
  const turn = view.getUint32(4, true);
  const sampleRate = view.getUint16(12, true);
  if (turn < currentTurn) return; // a reply the user already interrupted
  currentTurn = turn;

  const pcm = new Int16Array(buffer, HEADER_BYTES);
  if (!playbackCtx) playbackCtx = new AudioContext();
  if (playbackCtx.state === 'suspended') playbackCtx.resume();
  const audioBuffer = playbackCtx.createBuffer(1, pcm.length, sampleRate);
  const channel = audioBuffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i += 1) channel[i] = pcm[i] / 32768;

  const source = playbackCtx.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(playbackCtx.destination);
  const now = playbackCtx.currentTime;
  const start = Math.max(now + 0.01, nextStart);
  source.start(start);
  nextStart = start + audioBuffer.duration;
  playing.add(source);
  source.onended = () => playing.delete(source);
}

function stopPlayback() {
  for (const source of playing) {
    try { source.stop(); } catch (err) { /* already stopped */ }
  }
  playing.clear();
  nextStart = 0;
}

async function startMic() {
  if (micNodes) return;
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule('/pcm-worklet.js');
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  const source = audioCtx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(audioCtx, 'pcm-worklet', {
    processorOptions: { targetRate: 16000 },
  });
  node.port.onmessage = (event) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(event.data);
  };
  const mute = audioCtx.createGain();
  mute.gain.value = 0;
  source.connect(node);
  node.connect(mute).connect(audioCtx.destination);
  micNodes = { stream, source, node, mute };
  els.mic.textContent = 'Stop microphone';
  log('microphone streaming at 16 kHz');
}

function stopMic() {
  if (!micNodes) return;
  micNodes.node.port.onmessage = null;
  micNodes.stream.getTracks().forEach((track) => track.stop());
  micNodes.node.disconnect();
  micNodes.mute.disconnect();
  micNodes = null;
  els.mic.textContent = 'Start microphone';
  log('microphone stopped');
}

function parseWav(buffer) {
  // Minimal RIFF/WAVE reader for the committed fixtures: PCM16, mono.
  const view = new DataView(buffer);
  if (view.getUint32(0, false) !== 0x52494646) throw new Error('not a WAV file');
  let offset = 12;
  let sampleRate = 16000;
  let bits = 16;
  let channels = 1;
  let dataOffset = -1;
  let dataLength = 0;
  while (offset + 8 <= view.byteLength) {
    const id = view.getUint32(offset, false);
    const size = view.getUint32(offset + 4, true);
    if (id === 0x666d7420) {            // "fmt "
      channels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bits = view.getUint16(offset + 22, true);
    } else if (id === 0x64617461) {     // "data"
      dataOffset = offset + 8;
      dataLength = size;
    }
    offset += 8 + size + (size % 2);
  }
  if (dataOffset < 0 || bits !== 16) throw new Error('expected 16-bit PCM');
  const frames = Math.floor(dataLength / 2 / channels);
  const samples = new Float32Array(frames);
  for (let i = 0; i < frames; i += 1) {
    samples[i] = view.getInt16(dataOffset + i * 2 * channels, true) / 32768;
  }
  return { samples, sampleRate };
}

function resample(samples, from, to) {
  if (from === to) return samples;
  const length = Math.floor((samples.length * to) / from);
  const out = new Float32Array(length);
  const ratio = from / to;
  for (let i = 0; i < length; i += 1) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(samples.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
  }
  return out;
}

async function playDemoClip(name) {
  if (demoRunning) return;
  demoRunning = true;
  log(`streaming fixtures/${name}.wav through the socket`);
  const response = await fetch(`/fixtures/${name}.wav`);
  const { samples, sampleRate } = parseWav(await response.arrayBuffer());
  const audio = resample(samples, sampleRate, 16000);

  for (let offset = 0; offset + FRAME_SAMPLES <= audio.length; offset += FRAME_SAMPLES) {
    const frame = new Int16Array(FRAME_SAMPLES);
    for (let i = 0; i < FRAME_SAMPLES; i += 1) {
      frame[i] = Math.max(-1, Math.min(1, audio[offset + i])) * 32767;
    }
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(frame.buffer);
    await new Promise((resolve) => setTimeout(resolve, FRAME_MS));
  }
  log('demo clip finished sending');
  demoRunning = false;
}

els.mic.addEventListener('click', () => (micNodes ? stopMic() : startMic()));
document.getElementById('demoWeather').addEventListener('click', () => playDemoClip('demo-weather'));
document.getElementById('demoTime').addEventListener('click', () => playDemoClip('demo-time'));
document.getElementById('stop').addEventListener('click', () => {
  stopPlayback();
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'reset' }));
  log('stopped by user');
});

connect();
