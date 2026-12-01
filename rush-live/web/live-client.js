// Rush Live — WebSocket client for the GPT-Live-compatible session protocol.
import { base64FromBytes } from './audio.js';

export class LiveClient {
  constructor() {
    this.ws = null;
    this.seq = 0;
    this.session = null;
    this.open = false;
    this.handlers = new Map(); // type -> Set<fn>
    this.anyHandlers = new Set(); // (direction, evt) => void
  }

  on(type, fn) {
    if (!this.handlers.has(type)) this.handlers.set(type, new Set());
    this.handlers.get(type).add(fn);
    return () => this.handlers.get(type).delete(fn);
  }

  onAny(fn) {
    this.anyHandlers.add(fn);
    return () => this.anyHandlers.delete(fn);
  }

  _dispatch(evt) {
    for (const fn of this.anyHandlers) fn('in', evt);
    const set = this.handlers.get(evt.type);
    if (set) for (const fn of set) fn(evt);
    const star = this.handlers.get('*');
    if (star) for (const fn of star) fn(evt);
  }

  url() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    return `${proto}://${location.host}/v1/live/sessions`;
  }

  connect() {
    return new Promise((resolve, reject) => {
      let settled = false;
      const ws = new WebSocket(this.url());
      this.ws = ws;
      ws.onopen = () => {
        this.open = true;
        settled = true;
        resolve();
      };
      ws.onerror = () => {
        if (!settled) {
          settled = true;
          reject(new Error('连不上 Rush Live 服务，请先启动服务再重试。'));
        }
      };
      ws.onclose = (e) => {
        const wasOpen = this.open;
        this.open = false;
        this._dispatch({ type: 'client.socket_closed', code: e.code, reason: e.reason, wasOpen });
      };
      ws.onmessage = (e) => {
        if (typeof e.data !== 'string') return;
        let evt;
        try { evt = JSON.parse(e.data); } catch (_) { return; }
        if (evt && typeof evt.type === 'string') this._dispatch(evt);
      };
    });
  }

  send(type, fields = {}) {
    if (!this.open) return null;
    const event_id = `evt_${++this.seq}`;
    const evt = { type, event_id, ...fields };
    this.ws.send(JSON.stringify(evt));
    for (const fn of this.anyHandlers) fn('out', evt);
    return event_id;
  }

  start(session, timeoutMs = 8000) {
    return new Promise((resolve, reject) => {
      let eventId = null;
      const cleanup = () => { offStarted(); offError(); offClosed(); clearTimeout(timer); };
      const offStarted = this.on('session.started', (evt) => {
        cleanup();
        this.session = evt.session;
        resolve(evt.session);
      });
      const offError = this.on('error', (evt) => {
        const err = evt.error || {};
        if (!err.client_event_id || err.client_event_id === eventId) {
          cleanup();
          reject(new Error(err.message || '服务端拒绝了这次对话。'));
        }
      });
      const offClosed = this.on('client.socket_closed', () => {
        cleanup();
        reject(new Error('对话开始前连接就断开了。'));
      });
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error('服务端没有及时响应 session.start。'));
      }, timeoutMs);
      eventId = this.send('session.start', { session });
    });
  }

  sendAudio(pcm16) {
    if (!this.open || this.ws.bufferedAmount > 1 << 20) return false;
    const bytes = new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength);
    const evt = { type: 'session.input_audio.append', audio: base64FromBytes(bytes) };
    this.ws.send(JSON.stringify(evt));
    for (const fn of this.anyHandlers) fn('out-audio', { type: evt.type, samples: pcm16.length });
    return true;
  }

  async close(timeoutMs = 1500) {
    if (!this.ws) return;
    const ws = this.ws;
    if (this.open) {
      await new Promise((resolve) => {
        const off = this.on('session.closed', () => { off(); resolve(); });
        setTimeout(() => { off(); resolve(); }, timeoutMs);
        this.send('session.close');
      });
    }
    try { ws.close(); } catch (_) { /* closed */ }
    this.ws = null;
    this.open = false;
    this.session = null;
  }
}
