// Captures microphone audio, resamples it to 16 kHz mono, and posts 320-sample
// (20 ms) int16 frames to the main thread. Downsampling is a linear
// interpolation, which is enough for a demo and keeps the worklet tiny.

class PCMWorklet extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options && options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.ratio = sampleRate / this.targetRate;
    this.pending = [];
    this.pendingLength = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;

    const outLength = Math.floor(channel.length / this.ratio);
    for (let i = 0; i < outLength; i += 1) {
      const pos = i * this.ratio;
      const i0 = Math.floor(pos);
      const frac = pos - i0;
      const a = channel[i0];
      const b = i0 + 1 < channel.length ? channel[i0 + 1] : a;
      const sample = a * (1 - frac) + b * frac;
      this.pending.push(Math.max(-1, Math.min(1, sample)));
    }
    this.pendingLength = this.pending.length;

    while (this.pendingLength >= 320) {
      const frame = new Int16Array(320);
      for (let i = 0; i < 320; i += 1) {
        frame[i] = Math.round(this.pending[i] * 32767);
      }
      this.pending = this.pending.slice(320);
      this.pendingLength = this.pending.length;
      this.port.postMessage(frame.buffer, [frame.buffer]);
    }
    return true;
  }
}

registerProcessor('pcm-worklet', PCMWorklet);
