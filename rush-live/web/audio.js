// Rush Live — browser audio engine.
// One 24 kHz AudioContext for capture and playback (so Chrome's echo canceller
// sees Rush's voice), a simulated microphone fed from bundled samples, and level meters.

export const RATE = 24000;
export const CHUNK = 960; // 40 ms

export function rmsToLevel(rms) {
  const db = 20 * Math.log10(rms + 1e-9);
  return Math.min(1, Math.max(0, (db + 58) / 42));
}

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.capture = null;
    this.player = null;
    this.micStream = null;
    this.micSource = null;
    this.muted = false;
    this.monitorSim = true;
    this.sim = null;
    this.samples = new Map();
    this.played = 0;
    this.queued = 0;
    this.outRms = 0;
    this.inRms = 0;
    this.pushed = 0; // cumulative samples handed to the player (player sample index space)
    this.flushToken = 0;
    // callbacks
    this.onChunk = null; // (Int16Array, rms) => void
    this.onPlayerState = null; // ({played, queued, rms, playing}) => void
    this.onSimProgress = null; // ({name, frac, done}) => void
  }

  get ready() {
    return !!this.ctx;
  }

  async init() {
    if (this.ctx) {
      if (this.ctx.state !== 'running') await this.ctx.resume();
      return;
    }
    const ctx = new AudioContext({ sampleRate: RATE, latencyHint: 'interactive' });
    await ctx.audioWorklet.addModule(new URL('./worklets/capture.js', import.meta.url));
    await ctx.audioWorklet.addModule(new URL('./worklets/player.js', import.meta.url));

    const player = new AudioWorkletNode(ctx, 'rush-player', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { prebuffer: Math.round(RATE * 0.06) },
    });
    player.connect(ctx.destination);
    player.port.onmessage = (e) => this._onPlayer(e.data);

    const capture = new AudioWorkletNode(ctx, 'rush-capture', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { chunk: CHUNK },
    });
    const sink = ctx.createGain();
    sink.gain.value = 0;
    capture.connect(sink);
    sink.connect(ctx.destination);
    capture.port.onmessage = (e) => this._onCapture(e.data);

    this.ctx = ctx;
    this.player = player;
    this.capture = capture;
    if (ctx.state !== 'running') await ctx.resume();
  }

  async openMic() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('这个浏览器无法使用麦克风。');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    try {
      this.micSource = this.ctx.createMediaStreamSource(stream);
    } catch (err) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error('这个浏览器无法以 24 kHz 采集麦克风。请用 Chrome 或 Safari，或者改用示例语音。');
    }
    this.micSource.connect(this.capture);
    this.micStream = stream;
  }

  get hasMic() {
    return !!this.micSource;
  }

  closeMic() {
    if (this.micSource) {
      try { this.micSource.disconnect(); } catch (_) { /* already gone */ }
      this.micSource = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
  }

  setMuted(m) {
    this.muted = !!m;
  }

  // ---- outgoing stream ------------------------------------------------------
  _onCapture(chunk) {
    let data = chunk;
    if (this.sim) {
      const s = this.sim;
      const out = new Float32Array(chunk.length);
      const n = Math.min(chunk.length, s.data.length - s.pos);
      if (n > 0) out.set(s.data.subarray(s.pos, s.pos + n));
      s.pos += chunk.length;
      data = out;
      const done = s.pos >= s.data.length;
      if (done) this.sim = null;
      if (this.onSimProgress) this.onSimProgress({ name: s.name, frac: Math.min(1, s.pos / s.data.length), done });
    } else if (this.muted || !this.micSource) {
      data.fill(0);
    }
    let sum = 0;
    const pcm = new Int16Array(data.length);
    for (let i = 0; i < data.length; i++) {
      const v = Math.max(-1, Math.min(1, data[i]));
      sum += v * v;
      pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    this.inRms = Math.sqrt(sum / data.length);
    if (this.onChunk) this.onChunk(pcm, this.inRms);
  }

  async loadSample(name) {
    if (this.samples.has(name)) return this.samples.get(name);
    const res = await fetch(`/samples/${encodeURIComponent(name)}.wav`);
    if (!res.ok) throw new Error(`服务端没有示例语音「${name}」。`);
    const buf = await res.arrayBuffer();
    // decodeAudioData resamples to the context rate (24 kHz) with the browser's resampler.
    const audio = await this.ctx.decodeAudioData(buf);
    const data = new Float32Array(audio.getChannelData(0));
    const entry = { audio, data, durationMs: (data.length / RATE) * 1000 };
    this.samples.set(name, entry);
    return entry;
  }

  async injectSample(name) {
    const entry = await this.loadSample(name);
    this.sim = { name, data: entry.data, pos: 0 };
    if (this.monitorSim) {
      const src = this.ctx.createBufferSource();
      src.buffer = entry.audio;
      const g = this.ctx.createGain();
      g.gain.value = 0.55;
      src.connect(g);
      g.connect(this.ctx.destination);
      src.start();
      this._simMonitor = src;
    }
    return entry;
  }

  stopSample() {
    this.sim = null;
    if (this._simMonitor) {
      try { this._simMonitor.stop(); } catch (_) { /* ended */ }
      this._simMonitor = null;
    }
  }

  // ---- playback ---------------------------------------------------------------
  // Returns {start, end, rms, samples}: the player-sample range this delta occupies.
  play(pcmBytes) {
    const i16 = new Int16Array(pcmBytes.buffer, pcmBytes.byteOffset, pcmBytes.byteLength >> 1);
    const f32 = new Float32Array(i16.length);
    let sum = 0;
    for (let i = 0; i < i16.length; i++) {
      const v = i16[i] / 32768;
      f32[i] = v;
      sum += v * v;
    }
    const start = this.pushed;
    this.pushed += f32.length;
    this.player.port.postMessage({ type: 'push', samples: f32 }, [f32.buffer]);
    return { start, end: this.pushed, rms: Math.sqrt(sum / Math.max(1, i16.length)), samples: i16.length };
  }

  flush() {
    if (!this.player) return;
    const token = ++this.flushToken;
    this._flushPending = { token, pushedAtRequest: this.pushed };
    this.player.port.postMessage({ type: 'flush', token });
  }

  _onPlayer(m) {
    if (m.type === 'state') {
      this.played = m.played;
      this.queued = m.queued;
      this.outRms = m.rms;
      if (this.onPlayerState) this.onPlayerState(m);
    } else if (m.type === 'flushed') {
      // The queue was dropped at m.played. Audio pushed after the flush request was queued
      // behind the flush, so it now starts at the play head: shift its indices back.
      const p = this._flushPending;
      const from = p && p.token === m.token ? p.pushedAtRequest : this.pushed;
      const shift = m.played - from; // <= 0
      this.played = m.played;
      this.pushed += shift;
      this._flushPending = null;
      if (this.onFlushed) this.onFlushed({ played: m.played, from, shift });
    }
  }

  async close() {
    this.stopSample();
    this.closeMic();
    if (this.ctx) {
      try { await this.ctx.close(); } catch (_) { /* closed */ }
    }
    this.ctx = null;
    this.player = null;
    this.capture = null;
    this.pushed = 0;
    this.played = 0;
  }
}

export function bytesFromBase64(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

export function base64FromBytes(u8) {
  let s = '';
  const step = 0x8000;
  for (let i = 0; i < u8.length; i += step) {
    s += String.fromCharCode.apply(null, u8.subarray(i, i + step));
  }
  return btoa(s);
}
