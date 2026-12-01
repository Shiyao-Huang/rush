// Rush Live — microphone capture worklet.
// Runs on the audio clock (24 kHz context) and posts fixed-size Float32 chunks
// (default 960 samples = 40 ms). With no input connected it posts silence, so the
// outgoing stream keeps real-time pace in simulated-voice mode too.
class RushCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.size = opts.chunk || 960;
    this.buf = new Float32Array(this.size);
    this.n = 0;
  }

  process(inputs) {
    const input = inputs[0];
    const ch = input && input.length ? input[0] : null;
    const frames = ch ? ch.length : 128;
    for (let i = 0; i < frames; i++) {
      this.buf[this.n++] = ch ? ch[i] : 0;
      if (this.n === this.size) {
        const out = this.buf;
        this.port.postMessage(out, [out.buffer]);
        this.buf = new Float32Array(this.size);
        this.n = 0;
      }
    }
    return true;
  }
}

registerProcessor('rush-capture', RushCapture);
