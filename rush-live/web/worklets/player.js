// Rush Live — playback worklet.
// A chunk queue fed with Float32 PCM from the main thread. Starts after a small
// jitter buffer, plays sequentially, supports instant flush (barge-in), and reports
// the cumulative number of samples actually played plus the RMS of what it played.
class RushPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.prebuffer = opts.prebuffer || 1440; // 60 ms @ 24 kHz
    this.queue = [];
    this.readIdx = 0;
    this.queued = 0;
    this.played = 0;
    this.playing = false;
    this.waitQuanta = 0;
    this.sumSq = 0;
    this.count = 0;
    this.quanta = 0;
    this.gain = 1;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'push') {
        this.queue.push(m.samples);
        this.queued += m.samples.length;
      } else if (m.type === 'flush') {
        this.queue = [];
        this.readIdx = 0;
        this.queued = 0;
        this.playing = false;
        this.port.postMessage({ type: 'flushed', played: this.played, token: m.token });
      } else if (m.type === 'gain') {
        this.gain = m.value;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    const n = out.length;
    if (!this.playing && this.queued > 0) {
      this.waitQuanta++;
      // Start once the jitter buffer is full, or after ~90 ms with whatever is queued.
      if (this.queued >= this.prebuffer || this.waitQuanta > 17) {
        this.playing = true;
        this.waitQuanta = 0;
      }
    }
    let i = 0;
    if (this.playing) {
      while (i < n && this.queue.length) {
        const cur = this.queue[0];
        const take = Math.min(n - i, cur.length - this.readIdx);
        for (let k = 0; k < take; k++) {
          const s = cur[this.readIdx + k] * this.gain;
          out[i + k] = s;
          this.sumSq += s * s;
        }
        i += take;
        this.readIdx += take;
        this.queued -= take;
        this.played += take;
        this.count += take;
        if (this.readIdx >= cur.length) {
          this.queue.shift();
          this.readIdx = 0;
        }
      }
      if (!this.queue.length) this.playing = false;
    }
    for (; i < n; i++) out[i] = 0;
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);

    if (++this.quanta >= 6) {
      const rms = this.count ? Math.sqrt(this.sumSq / this.count) : 0;
      this.port.postMessage({ type: 'state', played: this.played, queued: this.queued, rms, playing: this.playing });
      this.quanta = 0;
      this.sumSq = 0;
      this.count = 0;
    }
    return true;
  }
}

registerProcessor('rush-player', RushPlayer);
