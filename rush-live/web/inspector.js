// Rush Live — inspector drawer: live engine telemetry, duplex timeline, model stack,
// settings and the raw protocol log. Every number comes from server events/endpoints.

import { stopLabel, cutLabel } from './chatlog.js';

const WINDOW_MS = 12000;

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

function fmt(v, digits = 1, unit = '') {
  if (v == null || !Number.isFinite(v)) return '—';
  return `${v.toFixed(digits)}${unit}`;
}

function dbToLevel(db) {
  if (db == null || !Number.isFinite(db)) return 0;
  return Math.min(1, Math.max(0, (db + 66) / 50));
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ---------------------------------------------------------------------------
// Sparkline (SVG)
// ---------------------------------------------------------------------------
class Spark {
  constructor(host, n = 40) {
    this.n = n;
    this.vals = [];
    const ns = 'http://www.w3.org/2000/svg';
    this.svg = document.createElementNS(ns, 'svg');
    this.svg.setAttribute('viewBox', '0 0 80 22');
    this.svg.setAttribute('preserveAspectRatio', 'none');
    this.svg.classList.add('spark');
    this.path = document.createElementNS(ns, 'path');
    this.svg.appendChild(this.path);
    host.appendChild(this.svg);
  }

  push(v) {
    if (!Number.isFinite(v)) return;
    this.vals.push(v);
    if (this.vals.length > this.n) this.vals.shift();
    const max = Math.max(...this.vals, 1e-6);
    const step = 80 / (this.n - 1);
    const off = this.n - this.vals.length;
    let d = '';
    this.vals.forEach((x, i) => {
      const px = (off + i) * step;
      const py = 21 - (x / max) * 19;
      d += `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`;
    });
    this.path.setAttribute('d', d);
  }
}

// ---------------------------------------------------------------------------
// 4-Lane Swimlane Duplex Timeline (canvas)
// Lane 1: User & Gate v9 | Lane 2: Async Producer | Lane 3: Pluggable Anchor | Lane 4: Kokoro TTS & Audio
// ---------------------------------------------------------------------------
const SCALE_COLORS = { '0.3b': '#5856D6', '0.8b': '#32ADE6', '2b': '#FF9500', '4b': '#FFD60A' };

export class Timeline {
  constructor(canvas, nowMs) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.nowMs = nowMs;
    this.ticks = [];
    this.rush = [];
    this.markers = [];
    this.producers = [];
    this.anchors = [];
    this.swaps = [];
    this.currentScale = '2b';
    this.producerEnabled = true;
    this.underruns = 0;
    this.hoverPos = null;
    this.threshold = null;
    this.active = false;
    this.canvas.addEventListener('mousemove', (ev) => {
      const r = this.canvas.getBoundingClientRect();
      this.hoverPos = { x: ev.clientX - r.left, y: ev.clientY - r.top };
    });
    this.canvas.addEventListener('mouseleave', () => { this.hoverPos = null; });
    this._frame = this._frame.bind(this);
    requestAnimationFrame(this._frame);
  }

  reset() {
    this.ticks = [];
    this.rush = [];
    this.markers = [];
    this.producers = [];
    this.anchors = [];
    this.swaps = [];
    this.underruns = 0;
  }

  addTick(t) {
    this.ticks.push(t);
    this._trim();
  }

  addRush(t0, t1, rms) {
    const last = this.rush[this.rush.length - 1];
    if (last && Math.abs(last.t1 - t0) < 2 && Math.abs(last.rms - rms) < 1e-9) last.t1 = t1;
    else this.rush.push({ t0, t1, rms });
    this._trim();
  }

  // Drop Rush audio that was flushed (never played) after a barge-in.
  truncateRush(atMs) {
    for (const r of this.rush) if (r.t1 > atMs) r.t1 = Math.max(r.t0, atMs);
    this.rush = this.rush.filter((r) => r.t1 > r.t0);
  }

  addMarker(t, kind, label) {
    this.markers.push({ t, kind, label });
    this._trim();
  }

  onProducer(e) {
    const at = e.at_ms != null ? e.at_ms : this.nowMs();
    if (e.phase === 'triggered') {
      this.producers.push({
        id: e.response_id, turn_id: e.turn_id || null, t0: at, t1: at + 60, open: true, phase: 'triggered',
        hint_mode: e.hint_mode || 'brief', preview: '', source: '', pacing_cue: '', model: e.producer_model || '2B',
      });
    } else {
      let item = e.turn_id
        ? this.producers.find((p) => p.turn_id === e.turn_id)
        : this.producers.find((p) => p.open && p.id === e.response_id);
      const dur = Math.max(30, Math.min(2000, e.latency_ms || (item ? at - item.t0 : 80)));
      if (!item) {
        item = { id: e.response_id, turn_id: e.turn_id || null, t0: at - dur, t1: at, open: false, phase: e.phase };
        this.producers.push(item);
      }
      if (e.phase === 'ready') {
        item.open = false;
        item.t1 = item.t0 + dur;
      } else {
        item.t1 = Math.min(item.t0 + 2000, Math.max(item.t0 + 25, at));
      }
      item.phase = e.phase || 'ready';
      item.hint_mode = e.hint_mode || item.hint_mode || 'brief';
      item.preview = e.hint_preview || item.preview || '';
      item.source = e.producer_source || item.source || 'memory';
      item.pacing_cue = e.pacing_cue || item.pacing_cue || '';
      if (e.consultant_badge) item.consultant_badge = e.consultant_badge;
      if (e.consultant_ms != null) item.consultant_ms = e.consultant_ms;
      if (e.producer_model) item.model = e.producer_model;
    }
    this._trim();
  }

  setProducerEnabled(on) {
    this.producerEnabled = !!on;
  }

  onAnchorSwap(e) {
    const t = this.nowMs();
    const next = String(e.scale || this.currentScale).toLowerCase();
    this.swaps.push({
      t, prev: this.currentScale.toUpperCase(), next: next.toUpperCase(),
      swap_ms: e.swap_ms, history_turns: e.history_turns ?? 0,
    });
    this.currentScale = next;
    this._trim();
  }

  onResponse(e) {
    const at = e.at_ms != null ? e.at_ms : this.nowMs();
    const id = e.response_id;
    if (e.phase === 'started') {
      const scale = String(e.anchor_scale || this.currentScale).toLowerCase();
      this.currentScale = scale;
      this.anchors.push({
        id, scale, t0: at, t1: at + 40, t_speak: null, open: true,
        producer_hit: !!e.producer_hit, lead_in: !!e.speculative, leak_stripped: false, tts_ttfb_ms: null,
      });
    } else {
      const a = this.anchors.find((x) => x.id === id);
      if (a) {
        a.t1 = Math.max(a.t0 + 20, at);
        if (e.phase === 'first_audio') {
          if (a.t_speak == null) a.t_speak = at;
          if (e.tts && e.tts.ttfb_ms != null) a.tts_ttfb_ms = e.tts.ttfb_ms;
        }
        if (e.phase === 'done' || e.phase === 'interrupted') {
          a.open = false;
          if (e.anchor_scale) a.scale = String(e.anchor_scale).toLowerCase();
          if (e.producer_hit != null) a.producer_hit = !!e.producer_hit;
          if (e.lead_in_used != null) a.lead_in = !!e.lead_in_used;
          if (e.leak_stripped) a.leak_stripped = true;
          if (e.metrics && e.metrics.tts_ttfb_ms != null) a.tts_ttfb_ms = e.metrics.tts_ttfb_ms;
        }
      }
    }
    this._trim();
  }

  _trim() {
    const cut = this.nowMs() - WINDOW_MS - 2000;
    while (this.ticks.length && this.ticks[0].t < cut) this.ticks.shift();
    while (this.rush.length && this.rush[0].t1 < cut) this.rush.shift();
    while (this.markers.length && this.markers[0].t < cut) this.markers.shift();
    while (this.producers.length && this.producers[0].t1 < cut) this.producers.shift();
    while (this.anchors.length && !this.anchors[0].open && this.anchors[0].t1 < cut) this.anchors.shift();
    while (this.swaps.length && this.swaps[0].t < cut) this.swaps.shift();
  }

  _frame() {
    requestAnimationFrame(this._frame);
    if (!this.active || document.hidden) return;
    const c = this.canvas;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = c.getBoundingClientRect();
    if (!rect.width) return;
    const W = Math.round(rect.width * dpr);
    const H = Math.round(rect.height * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width;
    const h = rect.height;
    ctx.clearRect(0, 0, w, h);

    const now = this.nowMs();
    const left = 62;
    const plotW = w - left - 6;
    const x = (t) => left + ((t - (now - WINDOW_MS)) / WINDOW_MS) * plotW;
    const fg2 = cssVar('--fg-2') || 'rgba(235,238,245,.56)';
    const fg3 = cssVar('--fg-3') || 'rgba(235,238,245,.3)';
    const hair = cssVar('--hairline') || 'rgba(255,255,255,.08)';
    const you = cssVar('--lane-you') || '#3CC8FF';
    const rushA = cssVar('--lane-rush-a') || '#FF8A4C';
    const rushB = cssVar('--lane-rush-b') || '#FF5E8A';

    const topPad = 14;
    const botPad = 16;
    const gap = 4;
    const lh = (h - topPad - botPad - gap * 3) / 4;
    const lanes = {
      user:     { top: topPad,                  h: lh, label: 'User/Gate' },
      producer: { top: topPad + (lh + gap),     h: lh, label: 'Producer' },
      anchor:   { top: topPad + (lh + gap) * 2, h: lh, label: 'Anchor' },
      tts:      { top: topPad + (lh + gap) * 3, h: lh, label: 'TTS/Audio' },
    };

    // grid: one hairline per second
    ctx.strokeStyle = hair;
    ctx.lineWidth = 1;
    for (let s = Math.ceil((now - WINDOW_MS) / 1000) * 1000; s <= now; s += 1000) {
      const gx = Math.round(x(s)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, 10);
      ctx.lineTo(gx, h - 16);
      ctx.stroke();
    }
    ctx.font = '10px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
    ctx.textBaseline = 'middle';
    for (const lane of Object.values(lanes)) {
      ctx.fillStyle = fg2;
      ctx.fillText(lane.label, 4, lane.top + lane.h / 2);
      ctx.fillStyle = hair;
      ctx.fillRect(left, lane.top + lane.h / 2, plotW, 1);
    }
    ctx.fillStyle = fg3;
    ctx.textAlign = 'right';
    ctx.fillText('now', w - 6, h - 7);
    ctx.fillText(`−${WINDOW_MS / 1000} s`, left + 26, h - 7);
    ctx.textAlign = 'left';

    // Lane 1: User mic & Gate v9
    for (const t of this.ticks) {
      const x1 = x(t.t);
      const x0 = x(t.t - 160);
      if (x1 < left) continue;
      const lv = dbToLevel(t.db);
      const bh = Math.max(1, lv * lanes.user.h * 0.9);
      ctx.globalAlpha = t.speech ? 0.92 : 0.3;
      ctx.fillStyle = you;
      ctx.fillRect(Math.max(left, x0 + 0.5), lanes.user.top + (lanes.user.h - bh) / 2, Math.max(1, x1 - x0 - 1), bh);
    }
    ctx.globalAlpha = 1;
    const pts = this.ticks.filter((t) => t.p != null && x(t.t) >= left);
    const yP = (p) => lanes.user.top + lanes.user.h - p * lanes.user.h;
    if (this.threshold != null) {
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = fg3;
      ctx.beginPath();
      ctx.moveTo(left, yP(this.threshold) + 0.5);
      ctx.lineTo(left + plotW, yP(this.threshold) + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (pts.length) {
      ctx.strokeStyle = cssVar('--fg') || '#fff';
      ctx.globalAlpha = 0.85;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      let prevT = null;
      for (const p of pts) {
        const px = x(p.t);
        const py = yP(p.p);
        if (prevT == null || p.t - prevT > 400) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        prevT = p.t;
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1;
    }

    // Lane 2: Async Producer (colored by MultiProducerRouter source + PacingDirector badge)
    if (!this.producerEnabled) {
      ctx.fillStyle = fg3;
      ctx.font = '10px -apple-system, sans-serif';
      ctx.fillText('编导已关闭（单主播对照）', left + 8, lanes.producer.top + lanes.producer.h / 2);
    }
    const prodColors = { 'pi-harness': '#BF5AF2', device_fc: '#FF9F0A', memory: '#30D158', web_fact: '#64D2FF', chitchat: '#30D158', 'rush-0.3b': '#30D158' };
    let hoverTip = null;
    for (const p of this.producers) {
      const endMs = p.open ? Math.min(now, p.t0 + 2000) : p.t1;
      const x0 = Math.max(left, x(p.t0));
      const x1 = Math.max(x0 + 4, x(endMs));
      if (x1 < left) continue;
      const col = p.phase === 'timeout' ? '#FF453A' : (p.phase === 'late_hold' ? '#FF9F0A' : (prodColors[p.source] || '#30D158'));
      const by = lanes.producer.top + 4;
      const bh = Math.max(8, lanes.producer.h - 8);
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x0, by, x1 - x0, bh);
      ctx.globalAlpha = 1;
      const pTag = p.consultant_badge
        ? `${p.consultant_badge}${p.consultant_ms != null ? ' ' + Math.round(p.consultant_ms) + 'ms' : ''}`
        : ((p.model || '').includes('pi-harness') ? 'pi编导' : ((p.model || '').includes('GLM') ? 'GLM联网' : ((p.model || '').includes('2b') || (p.model || '').includes('2B') ? '2B编导' : '0.3B编导')));
      if (x1 - x0 > 32) {
        ctx.fillStyle = '#0b0e14';
        ctx.font = '9px -apple-system, sans-serif';
        ctx.fillText(pTag, x0 + 3, by + bh / 2);
      }
      if (p.pacing_cue) {
        ctx.fillStyle = '#FFD60A';
        ctx.font = '9px -apple-system, sans-serif';
        ctx.fillText(`⚡${p.pacing_cue.slice(0, 8)}`, Math.min(x1 + 3, w - 70), by + bh / 2);
      }
      if (this.hoverPos && this.hoverPos.x >= x0 && this.hoverPos.x <= x1 && this.hoverPos.y >= by && this.hoverPos.y <= by + bh) {
        hoverTip = `[${p.source || 'producer'} · ${p.hint_mode || 'brief'}] ${p.preview || p.phase}`;
      }
    }

    // Lane 3: Pluggable Anchor (thinking translucent -> speaking solid) & Hot-Swap dividers
    for (const a of this.anchors) {
      const x0 = Math.max(left, x(a.t0));
      const x1 = Math.max(x0 + 4, x(a.open ? now : a.t1));
      if (x1 < left) continue;
      const col = SCALE_COLORS[a.scale] || '#FF9500';
      const by = lanes.anchor.top + 4;
      const bh = Math.max(8, lanes.anchor.h - 8);
      const xSpeak = a.t_speak != null ? Math.min(x1, Math.max(x0, x(a.t_speak))) : x1;
      // thinking phase
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.38;
      ctx.fillRect(x0, by, Math.max(2, xSpeak - x0), bh);
      // speaking phase
      if (x1 > xSpeak) {
        ctx.globalAlpha = 0.94;
        ctx.fillRect(xSpeak, by, x1 - xSpeak, bh);
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#0b0e14';
      ctx.font = '9.5px -apple-system, sans-serif';
      const tag = `${a.scale.toUpperCase()}${a.leak_stripped ? ' 🧹' : ''}`;
      if (x1 - x0 > 26) ctx.fillText(tag, x0 + 3, by + bh / 2);
    }
    for (const s of this.swaps) {
      const sx = Math.round(x(s.t)) + 0.5;
      if (sx < left) continue;
      ctx.strokeStyle = '#BF5AF2';
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(sx, lanes.anchor.top);
      ctx.lineTo(sx, lanes.anchor.top + lanes.anchor.h);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#BF5AF2';
      ctx.font = '9.5px -apple-system, sans-serif';
      ctx.fillText(`⇄ ${s.prev}→${s.next} · ${s.swap_ms}ms · 记忆${s.history_turns}轮`, Math.min(sx + 3, w - 150), lanes.anchor.top + 6);
    }

    // Lane 4: Kokoro TTS & Audio
    const grad = ctx.createLinearGradient(0, lanes.tts.top, 0, lanes.tts.top + lanes.tts.h);
    grad.addColorStop(0, rushA);
    grad.addColorStop(1, rushB);
    for (const r of this.rush) {
      const x0 = Math.max(left, x(r.t0));
      const x1 = x(r.t1);
      if (x1 < left) continue;
      const lv = Math.min(1, Math.max(0.12, (20 * Math.log10(r.rms + 1e-9) + 50) / 38));
      const bh = Math.max(2, lv * lanes.tts.h * 0.9);
      ctx.fillStyle = grad;
      ctx.globalAlpha = 0.9;
      ctx.fillRect(x0, lanes.tts.top + (lanes.tts.h - bh) / 2, Math.max(1, x1 - x0), bh);
    }
    ctx.globalAlpha = 1;
    const lastA = [...this.anchors].reverse().find((a) => a.tts_ttfb_ms != null);
    ctx.fillStyle = fg2;
    ctx.font = '9.5px -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(`${lastA ? `TTFB ${Math.round(lastA.tts_ttfb_ms)}ms · ` : ''}underrun ${this.underruns}`, w - 6, lanes.tts.top + 7);
    ctx.textAlign = 'left';

    // markers (end, barge_in, backchannel, cancel)
    const colors = { end: fg2, barge_in: cssVar('--marker-barge') || '#FF6B5E', backchannel: cssVar('--marker-bc') || '#FFD60A', cancel: fg2 };
    const rowEnd = [-Infinity, -Infinity];
    ctx.font = '10px -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif';
    for (const m of this.markers) {
      const mx = Math.round(x(m.t)) + 0.5;
      if (mx < left) continue;
      ctx.strokeStyle = colors[m.kind] || fg2;
      ctx.fillStyle = colors[m.kind] || fg2;
      ctx.beginPath();
      ctx.moveTo(mx, 8);
      ctx.lineTo(mx, h - 16);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(mx, 8, 2.5, 0, Math.PI * 2);
      ctx.fill();
      if (!m.label) continue;
      const tw = ctx.measureText(m.label).width;
      const lx = Math.min(mx + 5, w - tw - 4);
      const row = lx > rowEnd[0] + 6 ? 0 : lx > rowEnd[1] + 6 ? 1 : -1;
      if (row < 0) continue;
      ctx.fillText(m.label, lx, row === 0 ? 8 : 20);
      rowEnd[row] = lx + tw;
    }

    if (hoverTip && this.hoverPos) {
      const txt = hoverTip.slice(0, 64);
      const tw = ctx.measureText(txt).width + 10;
      const tx = Math.min(this.hoverPos.x + 6, w - tw - 4);
      const ty = Math.max(4, this.hoverPos.y - 20);
      ctx.fillStyle = 'rgba(18,22,30,0.92)';
      ctx.fillRect(tx, ty, tw, 16);
      ctx.fillStyle = '#fff';
      ctx.fillText(txt, tx + 5, ty + 8);
    }
  }
}

// ---------------------------------------------------------------------------
// Inspector
// ---------------------------------------------------------------------------
function fmtSetting(key, v) {
  if (key === 'speech_speed') return `${Number(v).toFixed(2)}×`;
  if (key === 'eou_threshold') return Number(v).toFixed(2);
  if (key === 'vad_threshold_db') return `${Math.round(v)} dB`;
  return `${Math.round(v)} ms`;
}

const ROLE = { turn: '轮次头', answer: '回答', answer_en: '英文回答', en: '英文', zh: '中文' };
const PRETTY = { encoder: '音频编码器', base: '基座模型', adapters: '适配器', adapter: '适配器', tts: '语音合成', runtime: '运行时', quant: '权重', vocoder: '语音合成', load_s: '加载耗时', turn_prefix: '轮次提示词', answer_format: '回答格式', router: '路由', note: '说明', display: '名称', model: '模型 ID', loaded: '已加载' };

export function prettyModelName(model) {
  if (model.display_name) return model.display_name;
  if (model.display) return model.display;
  if (model.stack && model.stack.display) return model.stack.display;
  const id = String(model.id || 'Rush');
  return id.replace(/^./, (c) => c.toUpperCase()).replace(/(\d)b$/i, '$1B');
}

export class Inspector {
  constructor(root, { nowMs, onSettings, onText, onClose, onTextOnly }) {
    this.onTextOnly = onTextOnly;
    this.history = [];
    this.lastTurnEnd = null;
    this.root = root;
    this.onSettings = onSettings;
    this.onText = onText;
    this.onClose = onClose;
    this.open = false;
    this.paused = false;
    this.logRows = [];
    this.runs = {};
    this.cfg = { voice: 'auto', eou_threshold: 0.88, max_silence_ms: 1280, barge_min_ms: 800, vad_threshold_db: 14, web_search: true, instructions: '' };

    this.timeline = new Timeline(root.querySelector('[data-timeline]'), nowMs);
    this.m = {};
    root.querySelectorAll('[data-metric]').forEach((n) => { this.m[n.dataset.metric] = n; });
    this.sparks = {};
    root.querySelectorAll('[data-spark]').forEach((n) => { this.sparks[n.dataset.spark] = new Spark(n); });

    // tabs
    this.tabs = [...root.querySelectorAll('[data-tab]')];
    this.panes = [...root.querySelectorAll('[data-pane]')];
    this.tabs.forEach((t) => t.addEventListener('click', () => this.showTab(t.dataset.tab)));
    root.querySelector('[data-close]').addEventListener('click', () => this.onClose && this.onClose());

    // typed input
    const form = root.querySelector('[data-text-form]');
    this.textInput = form.querySelector('input');
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      const v = this.textInput.value.trim();
      if (!v) return;
      this.textInput.value = '';
      this.onText && this.onText(v);
    });

    // settings
    this.voiceSel = root.querySelector('[data-voice]');
    this.sliders = {};
    root.querySelectorAll('[data-setting]').forEach((input) => {
      const key = input.dataset.setting;
      this.sliders[key] = input;
      const out = root.querySelector(`[data-setting-out="${key}"]`);
      const show = () => { if (out) out.textContent = fmtSetting(key, input.value); };
      input.addEventListener('input', () => { show(); this._emitSettings(); });
      show();
    });
    this.voiceSel.addEventListener('change', () => this._emitSettings());
    this.textOnlyBox = root.querySelector('[data-text-only]');
    if (this.textOnlyBox) this.textOnlyBox.addEventListener('change', () => this.onTextOnly && this.onTextOnly(this.textOnlyBox.checked));
    this.webSearch = root.querySelector('[data-web-search]');
    if (this.webSearch) this.webSearch.addEventListener('change', () => this._emitSettings());
    this.instructionsBox = root.querySelector('[data-instructions]');
    if (this.instructionsBox) {
      try {
        const saved = localStorage.getItem('rush_live_instructions') || '';
        if (saved) { this.instructionsBox.value = saved; this.cfg.instructions = saved; }
      } catch (_) {}
      this.instructionsBox.addEventListener('input', () => {
        try { localStorage.setItem('rush_live_instructions', this.instructionsBox.value); } catch (_) {}
        this._emitSettings();
      });
    }
    this.monitorToggle = root.querySelector('[data-monitor]');
    this.anchorModeSel = root.querySelector('[data-anchor-mode]');
    this.anchorScaleSel = root.querySelector('[data-anchor-scale]');
    this.anchorStatusEl = root.querySelector('[data-anchor-status]');
    const emitAnchor = () => {
      if (this.onSettings && this.anchorModeSel && this.anchorScaleSel) {
        this.onSettings({ ...this.cfg, anchor_mode: this.anchorModeSel.value, anchor_scale: this.anchorScaleSel.value });
      }
    };
    if (this.anchorModeSel) this.anchorModeSel.addEventListener('change', emitAnchor);
    if (this.anchorScaleSel) this.anchorScaleSel.addEventListener('change', emitAnchor);

    // log
    this.logList = root.querySelector('[data-log]');
    root.querySelector('[data-log-pause]').addEventListener('click', (e) => {
      this.paused = !this.paused;
      e.currentTarget.textContent = this.paused ? '继续' : '暂停';
      e.currentTarget.setAttribute('aria-pressed', String(this.paused));
    });
    root.querySelector('[data-log-clear]').addEventListener('click', () => {
      this.logRows = [];
      this.runs = {};
      this.logList.replaceChildren();
    });
  }

  setOpen(open) {
    this.open = open;
    this.root.dataset.open = String(open);
    this.root.setAttribute('aria-hidden', String(!open));
    this.root.inert = !open;
    this.timeline.active = open && this.currentTab() === 'live';
  }

  currentTab() {
    const t = this.tabs.find((x) => x.getAttribute('aria-selected') === 'true');
    return t ? t.dataset.tab : 'live';
  }

  showTab(name) {
    this.tabs.forEach((t) => t.setAttribute('aria-selected', String(t.dataset.tab === name)));
    this.panes.forEach((p) => { p.hidden = p.dataset.pane !== name; });
    this.timeline.active = this.open && name === 'live';
    if (name === 'events') this.logList.scrollTop = this.logList.scrollHeight;
  }

  focusText() {
    this.showTab('live');
    setTimeout(() => this.textInput.focus(), 60);
  }

  _emitSettings() {
    clearTimeout(this._settingsTimer);
    this._settingsTimer = setTimeout(() => {
      this.cfg = {
        voice: this.voiceSel.value || 'auto',
        speech_speed: this.sliders.speech_speed ? Number(this.sliders.speech_speed.value) : 1.0,
        eou_threshold: Number(this.sliders.eou_threshold.value),
        max_silence_ms: Number(this.sliders.max_silence_ms.value),
        barge_min_ms: Number(this.sliders.barge_min_ms.value),
        vad_threshold_db: Number(this.sliders.vad_threshold_db.value),
        web_search: this.webSearch ? this.webSearch.checked : true,
        instructions: this.instructionsBox ? this.instructionsBox.value.trim() : '',
        anchor_mode: this.anchorModeSel ? this.anchorModeSel.value : 'anchor_producer',
        anchor_scale: this.anchorScaleSel ? this.anchorScaleSel.value : '2b',
      };
      this.timeline.threshold = this.cfg.eou_threshold;
      this.onSettings && this.onSettings(this.cfg);
    }, 220);
  }

  applySession(session) {
    const r = (session && session.rush) || {};
    const ep = r.endpointing || {};
    const bi = r.barge_in || {};
    const voice = session && session.audio && session.audio.output && session.audio.output.voice;
    if (r.output && r.output.speed != null) this._setSlider('speech_speed', r.output.speed);
    if (ep.eou_threshold != null) this._setSlider('eou_threshold', ep.eou_threshold);
    if (ep.max_silence_ms != null) this._setSlider('max_silence_ms', ep.max_silence_ms);
    if (bi.min_ms != null) this._setSlider('barge_min_ms', bi.min_ms);
    if (r.vad && r.vad.threshold_db != null) this._setSlider('vad_threshold_db', r.vad.threshold_db);
    if (this.webSearch && r.tools) this.webSearch.checked = !!r.tools.web_search;
    if (this.webSearch && r.tools_available) {
      const on = !!r.tools_available.web_search;
      this.webSearch.disabled = !on;
      const help = this.webSearch.closest('.field') && this.webSearch.closest('.field').querySelector('.field__help');
      if (help && !on) help.textContent = '服务端没有找到 GLM Coding Plan 的 key，联网搜索不可用。';
    }
    if (voice && [...this.voiceSel.options].some((o) => o.value === voice)) this.voiceSel.value = voice;
    this.timeline.threshold = ep.eou_threshold != null ? ep.eou_threshold : this.timeline.threshold;
    if (this.instructionsBox && session && 'instructions' in session && document.activeElement !== this.instructionsBox) {
      this.instructionsBox.value = session.instructions || '';
    }
    this.cfg = {
      voice: this.voiceSel.value || 'auto',
      eou_threshold: Number(this.sliders.eou_threshold.value),
      max_silence_ms: Number(this.sliders.max_silence_ms.value),
      barge_min_ms: Number(this.sliders.barge_min_ms.value),
      vad_threshold_db: Number(this.sliders.vad_threshold_db.value),
      web_search: this.webSearch ? this.webSearch.checked : true,
      instructions: this.instructionsBox ? this.instructionsBox.value.trim() : '',
    };
    if (r.stack && !this.root.querySelector('[data-stack] .stack__row')) this.renderStack({ stack: r.stack }, r.mock);
  }

  _setSlider(key, v) {
    const s = this.sliders[key];
    if (!s) return;
    s.value = String(v);
    const out = this.root.querySelector(`[data-setting-out="${key}"]`);
    if (out) out.textContent = fmtSetting(key, v);
  }

  // ---- data from endpoints -----------------------------------------------------
  renderVoices(list) {
    const sel = this.voiceSel;
    const localNeural = (list || []).filter((v) => /^qwen3:/.test(v.id || ''));
    const cloud = (list || []).filter((v) => /^volc:/.test(v.id || ''));
    const autoLabel = localNeural.length
      ? '自动：Qwen3-TTS MLX（本地零云端）'
      : (cloud.length ? '自动：豆包云端音色（火山引擎）' : '自动（按回复语言）');
    sel.replaceChildren(new Option(autoLabel, 'auto'));
    for (const v of localNeural) sel.appendChild(new Option(`${v.name} · 本地 MLX`, v.id));
    for (const v of cloud) sel.appendChild(new Option(`${v.name} · 云端`, v.id));
    sel.appendChild(new Option('本机音色（延迟最低）', 'auto:local'));
    const rank = { premium: 0, enhanced: 1, default: 2 };
    const label = { premium: '高级', enhanced: '增强', default: '标准' };
    const usable = (list || []).filter((v) => /^(zh|en)/i.test(v.language || '') && /^com\.apple\.voice\./.test(v.id || ''));
    usable.sort((a, b) => (a.language || '').localeCompare(b.language || '') || (rank[a.quality] ?? 3) - (rank[b.quality] ?? 3) || (a.name || '').localeCompare(b.name || ''));
    for (const v of usable) {
      sel.appendChild(new Option(`${v.name}, ${v.language}${v.quality ? ` (${label[v.quality] || v.quality})` : ''}`, v.id));
    }
    sel.value = this.cfg.voice || 'auto';
  }

  renderStack(model, mock, runtime) {
    const host = this.root.querySelector('[data-stack]');
    host.replaceChildren();
    if (!model) {
      host.appendChild(el('p', 'muted', '服务端没有返回模型结构。'));
      return;
    }
    const head = el('div', 'stack__head');
    head.appendChild(el('span', 'stack__name', prettyModelName(model)));
    if (mock) head.appendChild(el('span', 'tag tag--mock', '模拟引擎'));
    host.appendChild(head);

    const rows = [];
    const addRow = (label, title, meta) => {
      const row = el('div', 'stack__row');
      row.appendChild(el('span', 'stack__key', label));
      const val = el('span', 'stack__val');
      val.appendChild(el('span', 'stack__title', title));
      if (meta) val.appendChild(el('span', 'stack__meta', meta));
      row.appendChild(val);
      rows.push(row);
    };
    const describe = (v) => {
      const bits = [];
      for (const [k, x] of Object.entries(v)) {
        if (x == null || typeof x === 'object' || ['name', 'id', 'source', 'ckpt'].includes(k)) continue;
        if (k === 'params') bits.push(`${(x / 1e6).toFixed(1)}M 参数`);
        else if (k === 'params_m') bits.push(`${x}M 参数`);
        else if (k === 'frozen') { if (!/frozen/i.test(String(v.role || ''))) bits.push(x ? '冻结' : '可训练'); }
        else if (k === 'layers') bits.push(`${x} 层`);
        else if (k === 'hidden') bits.push(`宽度 ${x}`);
        else if (k === 'rate_hz') bits.push(`${x} Hz 词元`);
        else if (k === 'step') bits.push(`第 ${x} 步`);
        else if (k === 'trained_rows') bits.push(`${x} 行控制词元`);
        else if (/sha256$/.test(k)) bits.push(`sha256 ${String(x).slice(0, 10)}…`);
        else if (k === 'role') bits.push(String(x));
        else if (k === 'has_reflex') bits.push(x ? '带 FastReflex 头' : '无 FastReflex 头');
        else if (typeof x === 'boolean') bits.push(x ? k.replace(/_/g, ' ') : `无 ${k.replace(/_/g, ' ')}`);
        else bits.push(`${k.replace(/_/g, ' ')} ${x}`);
      }
      return bits.join(', ');
    };
    const titleOf = (v) => v.name || v.id || v.source || v.ckpt || '';
    const src = model.stack || {};
    const order = ['encoder', 'base', 'adapters', 'tts'];
    const keys = [...order.filter((k) => k in src), ...Object.keys(src).filter((k) => !order.includes(k))];
    const quant = src.quant || model.quant;
    if (runtime && (runtime.engine || runtime.chip)) {
      const eng = [runtime.engine, runtime.mlx].filter(Boolean).join(' ');
      addRow('运行时', [eng, runtime.chip ? `· ${runtime.chip}` : ''].filter(Boolean).join(' '), [runtime.server, runtime.os].filter(Boolean).join(', '));
    } else if (src.runtime || model.runtime) {
      addRow('运行时', String(src.runtime || model.runtime));
    }
    if (quant) {
      const note = runtime && runtime.quant_notes ? runtime.quant_notes[quant] : '';
      const size = src.weights_mb != null ? `${src.weights_mb} MB` : '';
      addRow('权重', String(quant), [size, note].filter(Boolean).join(', '));
    }
    for (const k of keys) {
      const v = src[k];
      if (v == null || ['runtime', 'quant', 'weights_mb'].includes(k)) continue;
      const label = PRETTY[k] || k.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());
      if (Array.isArray(v)) {
        v.forEach((x) => (typeof x === 'object' ? addRow(label, titleOf(x), describe(x)) : addRow(label, String(x))));
      } else if (typeof v === 'object') {
        const vals = Object.values(v);
        if (!titleOf(v) && vals.length && vals.every((x) => x && typeof x === 'object')) {
          // role-keyed map, e.g. adapters: { turn: {...}, answer: {...} }
          for (const [role, x] of Object.entries(v)) addRow(`${label} · ${ROLE[role] || role}`, titleOf(x) || role, describe(x));
        } else {
          addRow(label, titleOf(v) || JSON.stringify(v), describe(v));
        }
      } else {
        const unit = /_s$/.test(k) ? ' s' : /_ms$/.test(k) ? ' ms' : /_mb$/.test(k) ? ' MB' : '';
        addRow(label, `${v}${unit}`);
      }
    }
    rows.forEach((r) => host.appendChild(r));
  }

  // ---- live events ----------------------------------------------------------------
  onTick(t) {
    this.timeline.addTick({ t: t.t_ms, db: t.mic_db, speech: !!t.speech, p: t.p_speak });
    // Between turns the engine may skip work (0 ms): keep the last active value and say so.
    for (const [key, v] of [['enc', t.enc_ms], ['lm', t.lm_ms]]) {
      if (v > 0) {
        this._set(key, fmt(v, 1, ' ms'));
        this._set(`${key}_note`, '本节拍');
      } else if (v === 0) {
        if (!this.m[key] || this.m[key].textContent === '—') this._set(key, fmt(0, 1, ' ms'));
        this._set(`${key}_note`, '当前空闲，显示上一次');
      }
    }
    this._set('tick', fmt(t.tick_ms, 1, ' ms'));
    this._set('pspeak', t.p_speak == null ? '—' : t.p_speak.toFixed(2));
    this._set('micdb', fmt(t.mic_db, 0, ' dB'));
    if (this.sparks.enc) this.sparks.enc.push(t.enc_ms);
    if (this.sparks.lm) this.sparks.lm.push(t.lm_ms);
    if (this.sparks.tick) this.sparks.tick.push(t.tick_ms);
  }

  onProducer(e) {
    this.timeline.onProducer(e);
    const q = (s) => this.root.querySelector(s);
    const mod = e.producer_model || '2B深推演';
    if (e.phase === 'triggered') {
      const m = q('[data-io-prod-meta]');
      const o = q('[data-io-prod-out]');
      const l = q('[data-io-leadin]');
      if (m) m.textContent = `${mod} · 异步深算中…`;
      if (o) o.textContent = '干货：…';
      if (l && e.lead_in_text) l.textContent = e.lead_in_text;
    } else if (e.phase === 'ready') {
      const m = q('[data-io-prod-meta]');
      const i = q('[data-io-prod-in]');
      const o = q('[data-io-prod-out]');
      const l = q('[data-io-leadin]');
      const tc = Array.isArray(e.tool_calls) && e.tool_calls.length ? ` · 工具:${e.tool_calls.map((t) => t.name).join(',')}` : '';
      const badge = e.consultant_badge ? ` · [${e.consultant_badge}${e.consultant_ms != null ? ' ' + Math.round(e.consultant_ms) + 'ms' : ''}]` : '';
      if (m) m.textContent = `${mod} · ${Math.round(e.latency_ms || 0)}ms · ${e.producer_source || 'deep'}${tc}${badge}`;
      if (i) i.textContent = `输入：${e.producer_input || '—'}`;
      if (o) o.textContent = `干货：${e.producer_output || e.hint_preview || '—'}`;
      if (l && e.lead_in_text) l.textContent = e.lead_in_text;
      this._lastProducerBrief = e.producer_output || e.hint_preview || '';
    }
  }

  onMetrics(m) {
    this._set('rtf', fmt(m.rtf, 2, '×'));
    if (this._totalMemMb != null) {
      this._set('mem', `${(this._totalMemMb / 1024).toFixed(2)} GB`);
    } else {
      this._set('mem', m.mem_mb != null ? `${Math.round(m.mem_mb)} MB` : '—');
      this._set('peak', m.peak_mem_mb != null ? `峰值 ${Math.round(m.peak_mem_mb)} MB` : '');
    }
    this._set('p50', m.tick_p50_ms != null ? `p50 ${fmt(m.tick_p50_ms, 1)} · p95 ${fmt(m.tick_p95_ms, 1)} ms` : '');
    if (m.quant) this._set('quant', String(m.quant));
  }

  updateRuntimeMem(rt) {
    if (!rt || rt.total_mem_mb == null) return;
    this._totalMemMb = Number(rt.total_mem_mb);
    this._set('mem', `${(this._totalMemMb / 1024).toFixed(2)} GB`);
    if (rt.hub_mem_mb != null && rt.backend_2b_mem_mb != null) {
      this._set('peak', `前台 ${(rt.hub_mem_mb / 1024).toFixed(2)} GB + 后台 ${(rt.backend_2b_mem_mb / 1024).toFixed(2)} GB`);
    }
  }

  onTurnEnd(e) {
    this.lastTurnEnd = e;
    const bits = [{ semantic: '语义判定', silence: '静音兜底', max_length: '长度上限' }[e.cause] || e.cause];
    if (e.p_speak != null) bits.push(`P ${e.p_speak.toFixed(2)}`);
    if (e.silence_ms != null) bits.push(`停顿 ${Math.round(e.silence_ms)} ms`);
    this._set('endpoint', bits.join(', '));
    this._set('decide', fmt(e.decide_ms, 1, ' ms'));
    this._set('utt', e.utterance_ms != null ? `${(e.utterance_ms / 1000).toFixed(2)} s` : '—');
  }

  onResponse(e) {
    this.timeline.onResponse(e);
    if (e.phase === 'started') {
      const q = (s) => this.root.querySelector(s);
      const am = q('[data-io-anch-meta]');
      const ao = q('[data-io-anch-out]');
      const l = q('[data-io-leadin]');
      if (am) am.textContent = '生成中…';
      if (ao) ao.textContent = '播报：…';
      if (l) l.textContent = '（由前台模型实时自然开口）';
      // a new reply: its rows show "…" until measured (an interrupted reply still fills what was measured)
      for (const k of ['ttft', 'ttfa', 'ttxt', 'spec', 'tts', 'tps', 'len', 'stop', 'voice']) this._set(k, '…');
      this._set('mode', e.mode === 'text' ? '仅文字' : '语音');
      if (e.mode === 'text') { this._set('ttfa', '不出声'); this._set('tts', '不出声'); this._set('voice', '不出声'); } else { this._set('ttxt', '—'); }
    }
    if (e.phase === 'started' && e.decode) {
      const d = e.decode;
      const bits = [d.temperature === 0 || d.temperature === 0.0 ? '贪心' : `温度 ${d.temperature}`];
      if (d.repetition_penalty != null) bits.push(`重复惩罚 ${d.repetition_penalty}`);
      if (d.no_repeat_ngram != null) bits.push(`禁止重复 ${d.no_repeat_ngram}-gram`);
      if (d.max_tokens != null) bits.push(`最多 ${d.max_tokens} 词元`);
      if (d.max_sentences) bits.push(`≤ ${d.max_sentences} 句`);
      if (d.soft_units) bits.push(`约 ${d.soft_units} 字的口语长度`);
      this._set('decoding', bits.join('，'));
    }
    if (e.phase === 'first_token') {
      let t = fmt(e.latency_ms, 0, ' ms');
      if (e.speculative && e.spec_lead_ms != null) t += `，预解码（提前 ${Math.round(e.spec_lead_ms)} ms 开始）`;
      this._set('ttft', t);
    }
    if (e.phase === 'first_text') this._set('ttxt', fmt(e.latency_ms, 0, ' ms'));
    if (e.phase === 'first_audio') {
      this._set('ttfa', fmt(e.latency_ms, 0, ' ms'));
      if (e.voice) this._set('voice', String(e.voice));
      const t = e.tts || {};
      if (t.ttfb_ms != null) this._set('tts', `${fmt(t.ttfb_ms, 0, ' ms')}（${t.engine === 'volc' ? `豆包${t.transport ? ' · ' + t.transport : ''}` : '本机'}）`);
    }
    if (e.phase === 'done' || e.phase === 'interrupted') {
      const end = e.phase === 'done' ? stopLabel(e.stop) : cutLabel(e.reason);
      this._fillReply(e.metrics, end);
      if (e.voice) this._set('voice', String(e.voice));
      this._addHistory(e, end);
      const q = (s) => this.root.querySelector(s);
      const am = q('[data-io-anch-meta]');
      const ao = q('[data-io-anch-out]');
      const l = q('[data-io-leadin]');
      const scaleLbl = `${String(e.anchor_scale || '0.3b').toUpperCase()} 主播`;
      const ttfa = e.metrics && e.metrics.first_audio_ms != null ? `首音 ${Math.round(e.metrics.first_audio_ms)}ms` : '';
      const hit = e.lead_in_used ? ' · 早开口晚承诺' : (e.producer_hit ? ' · 命中简报' : ' · 极速直出');
      if (am) am.textContent = `${scaleLbl}${ttfa ? ' · ' + ttfa : ''}${hit}`;
      if (l && !e.lead_in_used) l.textContent = '（纯闲聊极速直出，跳过编导）';
      if (ao) ao.textContent = `播报：${e.text || e.spoken_text || '—'}`;
    }
  }

  _fillReply(m, end) {
    this._set('stop', end || '—');
    if (!m) return;
    const v = (x, empty = '—') => (x == null ? empty : fmt(x, 0, ' ms'));
    this._set('mode', m.mode === 'text' ? '仅文字' : '语音');
    if (m.first_token_ms != null) {
      let t = v(m.first_token_ms);
      if (m.spec_lead_ms != null) t += `，预解码（提前 ${Math.round(m.spec_lead_ms)} ms 开始）`;
      this._set('ttft', t);
    } else {
      this._set('ttft', '没有解码出内容');
    }
    if (m.mode === 'text') {
      this._set('ttxt', v(m.first_text_ms, '没来得及出字'));
    } else {
      this._set('ttfa', v(m.first_audio_ms, '没来得及出声'));
      if (m.tts_ttfb_ms != null && this.m.tts && this.m.tts.textContent === '…') this._set('tts', v(m.tts_ttfb_ms));
      else if (m.tts_ttfb_ms == null) this._set('tts', '—');
    }
    this._set('spec', m.spec_lead_ms != null ? v(m.spec_lead_ms) : '没有预解码');
    this._set('tps', m.decode_tps != null ? `${fmt(m.decode_tps, 0)} tok/s（${fmt(m.decode_ms, 0, ' ms')} 解码 ${m.tokens} 词元）` : '—');
    this._set('len', `${m.chars} 字 · ${m.tokens} 词元`);
  }

  _addHistory(e, end) {
    const m = e.metrics || {};
    const t = this.lastTurnEnd;
    this.history.unshift({
      at: e.at_ms,
      cause: t ? `${{ semantic: '语义', silence: '静音', max_length: '上限' }[t.cause] || t.cause}${t.p_speak != null ? ' ' + Number(t.p_speak).toFixed(2) : ''}` : (m.source === 'text' ? '打字' : '—'),
      decide: t ? t.decide_ms : null,
      first: m.mode === 'text' ? m.first_text_ms : m.first_audio_ms,
      firstKind: m.mode === 'text' ? '字' : '声',
      tps: m.decode_tps,
      chars: m.chars,
      end,
      cut: e.phase !== 'done',
    });
    this.lastTurnEnd = null;
    this.history.length = Math.min(this.history.length, 10);
    this._renderHistory();
  }

  _renderHistory() {
    const host = this.root.querySelector('[data-history]');
    if (!host) return;
    if (!this.history.length) {
      host.replaceChildren(el('p', 'muted', '还没有回复。'));
      return;
    }
    const table = el('table', 'hist__table');
    const head = el('tr');
    for (const h of ['时间', '判定', '判定耗时', '首字/首声', '解码', '字数', '结束']) head.appendChild(el('th', null, h));
    const thead = el('thead');
    thead.appendChild(head);
    const tbody = el('tbody');
    for (const r of this.history) {
      const tr = el('tr', r.cut ? 'hist__cut' : null);
      const cells = [
        `${(r.at / 1000).toFixed(1)} s`, r.cause, r.decide != null ? `${Math.round(r.decide)} ms` : '—',
        r.first != null ? `${r.firstKind} ${Math.round(r.first)} ms` : '—', r.tps != null ? `${Math.round(r.tps)} tok/s` : '—',
        r.chars != null ? String(r.chars) : '—', r.end,
      ];
      for (const c of cells) tr.appendChild(el('td', null, c));
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    host.replaceChildren(table);
  }

  onInterrupt(e) {
    if (e.kind === 'barge_in') this._set('barge', `${fmt(e.reaction_ms, 0, ' ms')}${e.coherence != null ? `，回声相关 ${Number(e.coherence).toFixed(2)}` : ''}`);
  }

  onTool(e) {
    if (e.phase === 'started') this._set('tool', `联网搜索：${e.query || ''}`);
    if (e.phase === 'unavailable') this._set('tool', `联网搜索未开启（缺少智谱 key）：${e.query || ''}`);
    if (e.phase === 'done') {
      const src = (e.sources || []).map((x) => x.site || (x.url || '').replace(/^https?:\/\/([^/]+).*/, '$1')).filter(Boolean);
      const t = e.error ? `失败（${e.error}）` : `搜索 ${fmt(e.search_ms, 0, ' ms')} + ${e.model || 'GLM'} ${fmt(e.answer_ms, 0, ' ms')}`;
      this._set('tool', `${t}${src.length ? ` · ${src.slice(0, 3).join('、')}` : ''}`);
    }
  }

  onUsage(e) {
    if (e.usage && e.usage.seconds != null) this._set('usage', `${e.usage.seconds} s`);
  }

  setTextOnly(on) {
    if (this.textOnlyBox) this.textOnlyBox.checked = !!on;
  }

  _set(key, text) {
    const n = this.m[key];
    if (n && n.textContent !== text) n.textContent = text;
  }

  resetLive() {
    this.history = [];
    this.lastTurnEnd = null;
    this._renderHistory();
    for (const k of Object.keys(this.m)) if (!['quant'].includes(k)) this.m[k].textContent = /_note$|^p50$|^peak$/.test(k) ? '' : '—';
    this.timeline.reset();
  }

  // ---- protocol log ------------------------------------------------------------------
  log(dir, evt) {
    if (this.paused) return;
    const type = evt.type;
    const collapsible = type === 'session.input_audio.append' || type === 'session.output_audio.delta' || type === 'rush.tick' || type === 'rush.metrics' || type === 'session.output_transcript.delta';
    const side = dir.startsWith('out') ? 'out' : 'in';
    const summary = this._summary(evt);
    const key = `${side}|${type}`;
    // High-rate streams collapse into one row per type until a meaningful event arrives.
    if (collapsible && this.runs && this.runs[key]) {
      const run = this.runs[key];
      run.count++;
      run.countEl.textContent = `×${run.count}`;
      run.sumEl.textContent = summary;
      return;
    }
    if (!collapsible) this.runs = {};
    const row = el('li', `log__row log__row--${side}${type === 'error' ? ' log__row--err' : ''}`);
    row.appendChild(el('span', 'log__dir', side === 'out' ? '↑' : '↓'));
    row.appendChild(el('span', 'log__type', type));
    const countEl = el('span', 'log__count', '');
    row.appendChild(countEl);
    const sumEl = el('span', 'log__sum', summary);
    row.appendChild(sumEl);
    const stick = this.logList.scrollTop + this.logList.clientHeight >= this.logList.scrollHeight - 24;
    this.logList.appendChild(row);
    if (collapsible) {
      this.runs = this.runs || {};
      this.runs[key] = { count: 1, countEl, sumEl };
    }
    this.logRows.push(row);
    while (this.logRows.length > 80) this.logRows.shift().remove();
    if (stick) this.logList.scrollTop = this.logList.scrollHeight;
  }

  _summary(e) {
    switch (e.type) {
      case 'session.input_audio.append': return `${e.samples || 0} samples`;
      case 'session.output_audio.delta': return `${e.response_id || ''} [${e.start_ms}–${e.end_ms}]`;
      case 'rush.tick': return `t=${e.t_ms} mic ${fmt(e.mic_db, 0)} dB${e.p_speak != null ? ` P=${e.p_speak.toFixed(2)}` : ''} ${fmt(e.tick_ms, 1)} ms`;
      case 'rush.metrics': return `rtf ${fmt(e.rtf, 2)} mem ${fmt(e.mem_mb, 0)} MB`;
      case 'rush.state': return `${e.prev} → ${e.state} (${e.cause})`;
      case 'rush.turn': return `${e.phase} ${e.turn_id}${e.cause ? ` ${e.cause}` : ''}${e.p_speak != null ? ` P=${e.p_speak}` : ''}`;
      case 'rush.response': return `${e.phase} ${e.response_id}${e.latency_ms != null ? ` ${e.latency_ms} ms` : ''}${e.text ? ` "${e.text.slice(0, 24)}"` : ''}`;
      case 'rush.tool': return `${e.phase} ${e.name}${e.query ? ` 「${e.query}」` : ''}${e.search_ms != null ? ` 搜索 ${e.search_ms} ms` : ''}${e.answer_ms != null ? ` 回答 ${e.answer_ms} ms` : ''}`;
      case 'rush.interrupt': return `${e.kind} ${e.response_id}${e.reaction_ms != null ? ` ${e.reaction_ms} ms` : ''}`;
      case 'session.output_transcript.delta':
      case 'session.input_transcript.delta': return `"${e.delta}" [${e.start_ms}–${e.end_ms}]`;
      case 'error': return `${(e.error || {}).code}: ${(e.error || {}).message}`;
      case 'session.start': return JSON.stringify(e.session).slice(0, 140);
      case 'session.started': return `${(e.session || {}).id} rate ${(((e.session || {}).audio || {}).format || {}).rate}`;
      default: {
        const { type, ...rest } = e;
        const s = JSON.stringify(rest);
        return s.length > 140 ? `${s.slice(0, 140)}…` : s;
      }
    }
  }
}
