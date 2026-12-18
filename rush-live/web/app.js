// Rush Live — app controller. Wires the session protocol to the audio engine, orb,
// exchange captions and inspector. All numbers on screen come from the server.
import { AudioEngine, RATE, bytesFromBase64, rmsToLevel } from './audio.js';
import { LiveClient } from './live-client.js';
import { Orb } from './orb.js';
import { Exchange } from './captions.js';
import { Inspector, prettyModelName } from './inspector.js';
import { ModelMenu } from './model-menu.js';
import { ChatLog } from './chatlog.js';

const $ = (sel, root = document) => root.querySelector(sel);
const params = new URLSearchParams(location.search);
const SIM_ONLY = params.get('sim') === '1';

const SAMPLES = {
  ask: [
    { name: 'zh_beijing', text: '北京是中国的首都吗？' },
    { name: 'en_paris', text: 'What is the capital of France?' },
    { name: 'zh_movie', text: '给我推荐一部好看的电影吧' },
    { name: 'zh_intro', text: '你好，请用一句话介绍一下你自己' },
    { name: 'en_ocean', text: 'Tell me a fun fact about the ocean' },
    { name: 'zh_math', text: '一加一等于几？' },
    { name: 'zh_long_answer', text: '人工智能是计算机科学的一个分支…' },
  ],
  over: [
    { name: 'bc_en', text: '嗯' },
    { name: 'bc_dui', text: '对对' },
    { name: 'int_stop', text: '等一下，先停一下' },
    { name: 'int_wait', text: 'Wait, hold on a second' },
  ],
};
const ONBOARD = ['zh_beijing', 'en_paris', 'zh_movie'];

const STATE_COPY = {
  idle: '',
  listening: '在听',
  user_speaking: '正在听你说',
  endpointing: '判断你是否说完',
  thinking: '思考中',
  speaking: 'Rush 正在说',
  closed: '',
};

class App {
  constructor() {
    this.audio = new AudioEngine();
    this.client = null;
    this.session = 'idle';
    this.duplex = 'idle';
    this.serverSession = null;
    this.modelId = 'async-v3-2b-mlx';
    this.samplesSent = 0;
    this.currentResponse = null;
    this.cancelled = new Set();
    this.resumed = new Set();
    this.turnId = null;
    this.mock = false;
    this.settingsDirty = { endpointing: false, barge_in: false, voice: false, output_speed: false };
    this.cfg = { voice: 'auto', speech_speed: 1.0, eou_threshold: 0.88, max_silence_ms: 1280, barge_min_ms: 800, vad_threshold_db: 14, web_search: true, instructions: '', anchor_mode: 'anchor_producer', anchor_scale: '2b' };
    this.textOnly = localStorage.getItem('rush.output') === 'text'; // reply as text only (no voice)

    this.orb = new Orb($('[data-orb]'));
    this.exchange = new Exchange($('[data-exchange]'));
    this.inspector = new Inspector($('aside[data-inspector]'), {
      nowMs: () => this.nowMs(),
      onSettings: (cfg) => this.applySettings(cfg),
      onText: (text) => this.sendText(text),
      onClose: () => this.toggleInspector(false),
      onTextOnly: (on) => this.setTextOnly(on),
    });
    const cartBoxes = [...document.querySelectorAll('[data-cartridge-cb]')];
    const sendCarts = () => {
      if (!this.client || this.session !== 'live') return;
      const scale = (this.inspector.anchorScaleSel && this.inspector.anchorScaleSel.value) || '2b';
      const prefix = scale.replace('.', '');
      const ids = cartBoxes.filter((b) => b.checked).map((b) => `${b.value}_${prefix}`);
      this.client.send('rush.cartridge.update', { scale, cartridges: ids });
    };
    cartBoxes.forEach((b) => b.addEventListener('change', sendCarts));
    const autoToggle = $('[data-autoscale-sim]');
    if (autoToggle) {
      autoToggle.addEventListener('change', () => {
        if (this.client && this.session === 'live') {
          this.client.send('rush.autoscale.update', { enabled: true, simulate_low_power: autoToggle.checked });
        }
      });
    }
    const saveCfgBtn = $('[data-save-config]');
    const zhipuInput = $('[data-zhipu-key]');
    if (saveCfgBtn && zhipuInput) {
      saveCfgBtn.addEventListener('click', async () => {
        const key = zhipuInput.value.trim();
        if (!key) return;
        try {
          const r = await fetch('/v1/live/config', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ zhipu_api_key: key }),
          });
          const j = await r.json();
          zhipuInput.value = '';
          this.toast(j.web_search_available ? '智谱联网搜索配置已安全保存并启用。' : '配置已保存（0600）。');
        } catch (_) {
          this.toast('保存配置失败。');
        }
      });
    }

    this.el = {
      start: $('[data-start]'),
      startLabel: $('[data-start-label]'),
      mute: $('[data-mute]'),
      samplesBtn: $('[data-samples-btn]'),
      samples: $('[data-samples]'),
      inspectorBtn: $('[data-inspector-btn]'),
      stateLine: $('[data-state-line]'),
      conn: $('[data-conn]'),
      connLabel: $('[data-conn-label]'),
      latency: $('[data-latency]'),
      latencyVal: $('[data-latency-val]'),
      modelPill: $('[data-model-pill]'),
      modelBtn: $('[data-model-btn]'),
      mock: $('[data-mock]'),
      toasts: $('[data-toasts]'),
      monitor: $('[data-monitor]'),
      outputBtn: $('[data-output-btn]'),
      latencyLabel: $('[data-latency-label]'),
    };
    this.chat = new ChatLog($('[data-chat]'));

    this.anchorPreset = { mode: 'anchor_producer', scale: '2b', producer_backend: 'async-v3-2b-mlx' };
    this.userPickedPreset = false;
    this.modelMenu = new ModelMenu({
      button: this.el.modelBtn,
      menu: $('[data-model-menu]'),
      activeId: () => this.modelId,
      isLive: () => this.session === 'live',
      getAnchorState: () => this.anchorPreset,
      onAnchorPreset: (p) => this.applyAnchorPreset(p),
      onSelect: (id) => this.switchModel(id),
      onModels: (body) => {
        this.allModels = body.data || [];
        this.runtimeInfo = body.runtime || this.runtimeInfo;
        this.inspector.updateRuntimeMem(this.runtimeInfo);
        const cur = this.allModels.find((m) => m.id === this.modelId);
        if (cur && this.models) this.models = { model: cur, runtime: this.runtimeInfo };
      },
      toast: (msg) => this.toast(msg),
    });

    this.buildChips();
    this.bind();
    this.setTextOnly(this.textOnly, { quiet: true });
    this.audio.onPlayerState = () => {};
    this.audio.onFlushed = ({ from, shift }) => this.exchange.shiftAudio(from, shift);
    this.audio.onSimProgress = (p) => this.onSimProgress(p);
    this.loadEndpoints();
    this.pollHealth();
    this.frame = this.frame.bind(this);
    requestAnimationFrame(this.frame);
  }

  nowMs() {
    return (this.samplesSent / RATE) * 1000;
  }

  // ---- UI scaffolding ------------------------------------------------------------
  buildChips() {
    const mk = (s, kind) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip';
      b.dataset.sample = s.name;
      b.dataset.kind = kind;
      b.textContent = s.text;
      b.addEventListener('click', () => this.speakSample(s.name));
      return b;
    };
    const onboard = $('[data-onboard-chips]');
    for (const name of ONBOARD) onboard.appendChild(mk(SAMPLES.ask.find((s) => s.name === name), 'ask'));
    for (const s of SAMPLES.ask) $('[data-chips-ask]').appendChild(mk(s, 'ask'));
    for (const s of SAMPLES.over) $('[data-chips-over]').appendChild(mk(s, 'over'));
  }

  bind() {
    this.el.start.addEventListener('click', () => {
      if (this.session === 'idle') this.start({ sim: SIM_ONLY });
      else if (this.session === 'live') this.end();
    });
    this.el.mute.addEventListener('click', () => this.toggleMute());
    this.el.outputBtn.addEventListener('click', () => this.setTextOnly(!this.textOnly));
    this.el.samplesBtn.addEventListener('click', () => this.toggleSamples());
    this.el.inspectorBtn.addEventListener('click', () => this.toggleInspector());
    this.toggleInspector(true);  // show live latency/TPS/timeline monitor by default (press I to hide)
    this.el.monitor.addEventListener('change', () => { this.audio.monitorSim = this.el.monitor.checked; });

    document.addEventListener('keydown', (e) => {
      const typing = e.target instanceof HTMLElement && e.target.matches('input, textarea, select');
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        this.toggleInspector(true);
        this.inspector.focusText();
        return;
      }
      if (e.key === 'Escape') {
        if (!this.el.samples.hidden) this.toggleSamples(false);
        else if (this.inspector.open) this.toggleInspector(false);
        return;
      }
      if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'i' || e.key === 'I') this.toggleInspector();
      if (e.key === 't' || e.key === 'T') this.setTextOnly(!this.textOnly);
    });
    document.addEventListener('pointerdown', (e) => {
      if (!this.el.samples.hidden && !this.el.samples.contains(e.target) && !this.el.samplesBtn.contains(e.target)) {
        this.toggleSamples(false);
      }
    });
    window.addEventListener('pagehide', () => { if (this.client) this.client.close(200); });
  }

  setSession(s) {
    this.session = s;
    document.body.dataset.session = s;
    const label = { idle: '开始', connecting: '连接中', live: '结束', ending: '正在结束' }[s];
    this.el.startLabel.textContent = label;
    this.el.start.disabled = s === 'connecting' || s === 'ending';
    this.el.start.setAttribute('aria-label', s === 'live' ? '结束对话' : '开始对话');
    if (s === 'live') this.setConn('live', this.simOnly ? '通话中 · 示例语音' : '通话中');
    else if (s === 'connecting') this.setConn('connecting', '连接中');
    if (s === 'idle') this.pollHealth();
  }

  setDuplex(state, cause) {
    this.duplex = state;
    document.body.dataset.duplex = state;
    this.orb.setState(state === 'closed' ? 'idle' : state);
    if (cause === 'barge_in' && state === 'user_speaking') {
      this.flashState('你打断了 Rush，正在听');
    } else if (!this.flashUntil || performance.now() > this.flashUntil) {
      this.el.stateLine.textContent = STATE_COPY[state] ?? '';
      delete this.el.stateLine.dataset.flash;
    }
  }

  flashState(text, ms = 1400) {
    this.el.stateLine.textContent = text;
    this.el.stateLine.dataset.flash = '';
    this.flashUntil = performance.now() + ms;
    clearTimeout(this._flashTimer);
    this._flashTimer = setTimeout(() => {
      this.flashUntil = 0;
      delete this.el.stateLine.dataset.flash;
      this.el.stateLine.textContent = this.session === 'live' ? STATE_COPY[this.duplex] ?? '' : '';
    }, ms);
  }

  setConn(state, label) {
    this.el.conn.dataset.state = state;
    this.el.connLabel.textContent = label;
  }

  toast(message, ms = 4800) {
    if (!message) return;
    const t = document.createElement('div');
    t.className = 'toast';
    t.textContent = message;
    this.el.toasts.appendChild(t);
    setTimeout(() => {
      t.dataset.leaving = '';
      setTimeout(() => t.remove(), 320);
    }, ms);
    while (this.el.toasts.children.length > 3) this.el.toasts.firstChild.remove();
  }

  toggleSamples(force) {
    const open = force ?? this.el.samples.hidden;
    this.el.samples.hidden = !open;
    this.el.samplesBtn.setAttribute('aria-expanded', String(open));
  }

  toggleInspector(force) {
    const open = force ?? !this.inspector.open;
    this.inspector.setOpen(open);
    document.body.dataset.drawer = open ? 'open' : 'closed';
    this.el.inspectorBtn.setAttribute('aria-expanded', String(open));
  }

  /** Text-only replies: Rush shows text as it decodes and makes no sound. Applies from the next reply on. */
  setTextOnly(on, { quiet = false } = {}) {
    this.textOnly = !!on;
    localStorage.setItem('rush.output', this.textOnly ? 'text' : 'voice');
    document.body.dataset.output = this.textOnly ? 'text' : 'voice';
    const b = this.el.outputBtn;
    b.setAttribute('aria-pressed', String(this.textOnly));
    b.setAttribute('aria-label', this.textOnly ? '改回语音回复' : '仅文字回复（不出声）');
    b.title = this.textOnly ? '现在是仅文字回复。点一下改回语音（T）' : '仅文字回复：Rush 不出声，直接显示文字（T）';
    this.el.latencyLabel.textContent = this.textOnly ? '说完→出字' : '说完→出声';
    this.el.latency.title = this.textOnly ? '从你说完到 Rush 的第一个字出现的时间' : '从你说完到 Rush 发出第一个声音的时间';
    this.el.latency.hidden = true;
    this.inspector.setTextOnly(this.textOnly);
    if (this.textOnly && this.currentResponse) { // silence a voice reply that is still playing
      this.cancelled.add(this.currentResponse);
      this.audio.flush();
    }
    if (this.client && this.session === 'live') {
      this.client.send('session.update', { session: { rush: { output: { audio: !this.textOnly } } } });
    }
    if (!quiet) this.flashState(this.textOnly ? '仅文字回复：Rush 不出声' : '语音回复', 1600);
  }

  /** Start or end the conversation (menu / shortcut). */
  toggleConversation() {
    if (this.session === 'idle') this.start({ sim: SIM_ONLY });
    else if (this.session === 'live') this.end();
  }

  toggleMute() {
    const muted = !this.audio.muted;
    this.audio.setMuted(muted);
    this.el.mute.setAttribute('aria-pressed', String(muted));
    this.el.mute.setAttribute('aria-label', muted ? '取消麦克风静音' : '麦克风静音');
    if (this.client && this.session === 'live') {
      this.client.send(muted ? 'session.input_audio.mute' : 'session.input_audio.unmute');
    }
  }

  // ---- endpoints ---------------------------------------------------------------------
  async loadEndpoints() {
    try {
      const res = await fetch('/v1/models');
      if (res.ok) {
        const body = await res.json();
        const all = body.data || [];
        const saved = (() => { try { return localStorage.getItem('rush.model'); } catch (_) { return null; } })();
        const model = all.find((m) => m.id === saved && m.available) || all.find((m) => m.loaded) || all.find((m) => m.id === this.modelId) || all[0];
        this.allModels = all;
        this.runtimeInfo = body.runtime || null;
        this.renderModelMenu(all);
        if (model) {
          if (!this.userPickedPreset) {
            this.modelId = model.id || this.modelId;
            const idToScale = { 'rush-0.3b': '0.3b', 'rush-0.8b': '0.8b', 'async-v3-2b-mlx': '2b', 'rush-4b': '4b' };
            if (idToScale[this.modelId]) {
              this.anchorPreset.scale = idToScale[this.modelId];
              this.anchorPreset.mode = 'anchor_producer';
              this.anchorPreset.producer_backend = 'async-v3-2b-mlx';
            }
          }
          this.models = { model, runtime: body.runtime || null };
          const mock = !!(body.mock || (model.stack && /mock/i.test(String(model.stack.runtime || ''))));
          this.setMock(mock);
          this.renderModelPill(model, mock, body.runtime);
          this.inspector.renderStack(model, mock, body.runtime);
          this.inspector.updateRuntimeMem(body.runtime);
        }
      }
    } catch (_) { /* server offline; the health poll reports it */ }
    try {
      const res = await fetch('/v1/voices');
      if (res.ok) {
        const body = await res.json();
        this.inspector.renderVoices(body.data || []);
      }
    } catch (_) { /* optional */ }
  }

  renderModelMenu(all) {
    this.modelMenu.set({ data: all, runtime: this.runtimeInfo });
  }

  async switchModel(id) {
    const model = (this.allModels || []).find((m) => m.id === id);
    if (!model || id === this.modelId) return;
    this.modelId = id;
    try { localStorage.setItem('rush.model', id); } catch (_) { /* private mode */ }
    this.models = { model, runtime: this.runtimeInfo };
    this.renderModelPill(model, this.mock, this.runtimeInfo);
    this.inspector.renderStack(model, this.mock, this.runtimeInfo);
    if (this.session === 'live') {  // full duplex restarts cleanly on the new model
      await this.end();
      await this.start({ sim: this.simOnly || false });
    }
  }

  _formatAnchorPill(mode, scale, producerBackend) {
    const s = String(scale || '0.3b').toLowerCase();
    const labelMap = { '0.3b': '0.3B', '0.8b': '0.8B', '2b': '2B', '4b': '4B' };
    const base = labelMap[s] || s.toUpperCase();
    if (mode === 'single') return `${base} (单主播)`;
    if (producerBackend === 'pi-harness') return `${base} + pi Harness编导`;
    if (mode === 'dual_03b' || producerBackend === 'rush-0.3b') return 'Dual-0.3B (0.3B+0.3B)';
    return `${base} + 2B 编导`;
  }

  applyAnchorPreset(preset) {
    const mode = preset.mode || 'anchor_producer';
    const scale = preset.scale || this.anchorPreset.scale || '2b';
    const producer_backend = preset.producer_backend || 'rush-0.3b';
    const scaleToModel = { '0.3b': 'rush-0.3b', '0.8b': 'rush-0.8b', '2b': 'async-v3-2b-mlx', '4b': 'rush-4b' };
    if (preset.modelId || scaleToModel[scale]) this.modelId = preset.modelId || scaleToModel[scale];
    this.userPickedPreset = true;
    this.anchorPreset = { mode, scale, producer_backend };
    if (this.el.modelPill) this.el.modelPill.textContent = this._formatAnchorPill(mode, scale, producer_backend);
    if (this.inspector.anchorModeSel) this.inspector.anchorModeSel.value = mode;
    if (this.inspector.anchorScaleSel) this.inspector.anchorScaleSel.value = scale;
    this.cfg.anchor_mode = mode;
    this.cfg.anchor_scale = scale;
    this.inspector.timeline.setProducerEnabled(mode !== 'single');
    if (this.client && this.session === 'live') {
      this.client.send('rush.anchor.update', { mode, scale, producer_backend });
    }
  }

  renderModelPill(model, mock, runtime) {
    const name = prettyModelName(model);
    const rt = (runtime && runtime.engine) || model.runtime || (model.stack && model.stack.runtime) || '';
    const rtLabel = /^mlx/i.test(rt) ? 'MLX' : rt;
    this.el.modelPill.textContent = this._formatAnchorPill(this.anchorPreset.mode, this.anchorPreset.scale) || `${name} · ${rtLabel} · 本机`;
  }

  setMock(mock) {
    this.mock = mock;
    this.el.mock.hidden = !mock;
  }

  async pollHealth() {
    clearTimeout(this._healthTimer);
    const seq = (this._healthSeq = (this._healthSeq || 0) + 1);
    if (this.session !== 'idle') return;
    try {
      const res = await fetch('/health', { cache: 'no-store' });
      const body = res.ok ? await res.json() : {};
      const ok = res.ok && body.ok !== false;
      if (this.session === 'idle') {
        if (ok && body.loading) this.setConn('checking', '正在加载模型');
        else this.setConn(ok ? 'ready' : 'offline', ok ? '就绪' : '服务不可用');
      }
    } catch (_) {
      if (this.session === 'idle') this.setConn('offline', '服务未启动');
    }
    if (seq === this._healthSeq && this.session === 'idle') {
      this._healthTimer = setTimeout(() => this.pollHealth(), 5000);
    }
  }

  // ---- session lifecycle -----------------------------------------------------------------
  async start({ sim = false } = {}) {
    if (this.session !== 'idle') return;
    this.setSession('connecting');
    this.el.stateLine.textContent = '连接中';
    this.toggleSamples(false);
    try {
      await this.audio.init();
      this.simOnly = true;
      if (!sim) {
        try {
          await this.audio.openMic();
          this.simOnly = false;
        } catch (err) {
          const denied = err && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
          this.toast(denied ? '麦克风权限已关闭。可以先用示例语音和 Rush 对话。' : `${err.message || '麦克风不可用。'} 可以改用示例语音。`);
        }
      }
      const client = new LiveClient();
      this.client = client;
      client.onAny((dir, evt) => this.inspector.log(dir, evt));
      this.wire(client);
      await client.connect();

      const rush = { telemetry: true, output: { audio: !this.textOnly, speed: Number(this.cfg.speech_speed || 1.0) } };
      if (this.settingsDirty.endpointing) rush.endpointing = { eou_threshold: this.cfg.eou_threshold, max_silence_ms: this.cfg.max_silence_ms };
      if (this.settingsDirty.barge_in) rush.barge_in = { min_ms: this.cfg.barge_min_ms };
      if (this.settingsDirty.vad) rush.vad = { threshold_db: this.cfg.vad_threshold_db };
      if (this.settingsDirty.tools) rush.tools = { web_search: this.cfg.web_search };
      const audio = { format: { type: 'audio/pcm', rate: RATE } };
      if (this.settingsDirty.voice) audio.output = { voice: this.cfg.voice };

      this.samplesSent = 0;
      this.cancelled.clear();
      this.resumed.clear();
      this.inspector.resetLive();
      this.exchange.clear();
      this.chat.clear();
      const entry = (this.allModels || []).find((m) => m.id === this.modelId);
      if (entry && !entry.loaded) {  // load it with a visible state instead of a long "Connecting"
        this.el.stateLine.textContent = `正在加载 ${prettyModelName(entry)}…`;
        if (!(await this.modelMenu.load(this.modelId))) throw new Error(`无法加载 ${prettyModelName(entry)}。`);
        this.el.stateLine.textContent = '连接中';
      }
      const startPayload = { model: this.modelId, audio, delegation: { type: 'client' }, rush };
      const initInst = (this.inspector.cfg && this.inspector.cfg.instructions) || this.cfg.instructions || '';
      if (initInst) startPayload.instructions = initInst;
      const session = await client.start(startPayload);
      this.serverSession = session;
      this.setMock(!!(session.rush && session.rush.mock) || this.mock);
      this.inspector.applySession(session);
      this.cfg = { ...this.inspector.cfg }; // the server's effective values are the baseline
      if (this.anchorPreset) {
        client.send('rush.anchor.update', this.anchorPreset);
      }
      this.audio.onChunk = (pcm, rms) => this.onChunk(pcm, rms);
      this.setSession('live');
      if (this.audio.muted) client.send('session.input_audio.mute');
      if (this.duplex === 'idle' || this.duplex === 'closed') this.setDuplex('listening', 'session_started');
    } catch (err) {
      this.toast(err && err.message ? err.message : '无法开始对话。');
      await this.teardown();
    }
  }

  async end() {
    if (this.session !== 'live') return;
    this.setSession('ending');
    this.audio.onChunk = null;
    this.audio.stopSample();
    this.audio.flush();
    const c = this.client;
    this.client = null;
    if (c) await c.close();
    await this.teardown();
  }

  async teardown() {
    this.audio.onChunk = null;
    this.audio.stopSample();
    this.audio.flush();
    this.audio.closeMic();
    if (this.client) {
      const c = this.client;
      this.client = null;
      try { await c.close(300); } catch (_) { /* closed */ }
    }
    this.currentResponse = null;
    this.turnId = null;
    this.setDuplex('idle', 'session_closed');
    this.setSession('idle');
    this.el.stateLine.textContent = '';
    document.querySelectorAll('.chip[data-playing]').forEach((c) => { delete c.dataset.playing; c.style.setProperty('--p', 0); });
  }

  // ---- outgoing audio --------------------------------------------------------------------
  onChunk(pcm, rms) {
    if (!this.client || this.session !== 'live') return;
    if (this.client.sendAudio(pcm)) this.samplesSent += pcm.length;
    if (this.turnId && (this.duplex === 'user_speaking' || this.duplex === 'endpointing')) {
      const level = Math.min(1, Math.max(0, (20 * Math.log10(rms + 1e-9) + 46) / 30));
      this.exchange.pushLevel(level);
      this.chat.pushLevel(this.turnId, level);
    }
  }

  async speakSample(name) {
    this.toggleSamples(false);
    if (this.session === 'idle') {
      let granted = false;
      try {
        const p = await navigator.permissions.query({ name: 'microphone' });
        granted = p.state === 'granted';
      } catch (_) { /* permissions API unavailable */ }
      await this.start({ sim: SIM_ONLY || !granted });
      if (this.session !== 'live') return;
      await new Promise((r) => setTimeout(r, 320)); // a little silence before speech
    }
    if (this.session !== 'live') return;
    try {
      await this.audio.injectSample(name);
    } catch (err) {
      this.toast(err.message);
    }
  }

  onSimProgress({ name, frac, done }) {
    document.querySelectorAll(`.chip[data-sample="${name}"]`).forEach((c) => {
      if (done) {
        delete c.dataset.playing;
        c.style.setProperty('--p', 0);
      } else {
        c.dataset.playing = '';
        c.style.setProperty('--p', frac.toFixed(3));
      }
    });
  }

  sendText(text) {
    const go = () => {
      if (!this.client || this.session !== 'live') return;
      this.exchange.typedTurn(text);
      this.chat.typedTurn(text);
      this.client.send('rush.text.append', { text });
    };
    if (this.session === 'live') go();
    else if (this.session === 'idle') this.start({ sim: true }).then(go);
  }

  applySettings(cfg) {
    const prev = this.cfg;
    this.cfg = cfg;
    if (cfg.eou_threshold !== prev.eou_threshold || cfg.max_silence_ms !== prev.max_silence_ms) this.settingsDirty.endpointing = true;
    if (cfg.barge_min_ms !== prev.barge_min_ms) this.settingsDirty.barge_in = true;
    if (cfg.vad_threshold_db !== prev.vad_threshold_db) this.settingsDirty.vad = true;
    if (cfg.web_search !== prev.web_search) this.settingsDirty.tools = true;
    if (cfg.voice !== prev.voice) this.settingsDirty.voice = true;
    if (cfg.speech_speed !== prev.speech_speed) this.settingsDirty.output_speed = true;
    if (cfg.instructions !== prev.instructions) this.settingsDirty.instructions = true;
    if (this.client && this.session === 'live' && cfg.anchor_mode && cfg.anchor_scale && (cfg.anchor_mode !== prev.anchor_mode || cfg.anchor_scale !== prev.anchor_scale)) {
      const payload = cfg.anchor_mode === 'dual_03b'
        ? { mode: 'dual_03b', scale: '0.3b', producer_backend: 'rush-0.3b' }
        : { mode: cfg.anchor_mode, scale: cfg.anchor_scale, producer_backend: 'rule' };
      this.client.send('rush.anchor.update', payload);
    }
    if (!this.client || this.session !== 'live') return;
    const session = {};
    if (this.settingsDirty.voice) session.audio = { output: { voice: cfg.voice } };
    if (this.settingsDirty.instructions) session.instructions = cfg.instructions || '';
    const rush = {};
    if (this.settingsDirty.output_speed) rush.output = { audio: !this.textOnly, speed: Number(cfg.speech_speed || 1.0) };
    if (this.settingsDirty.endpointing) rush.endpointing = { eou_threshold: cfg.eou_threshold, max_silence_ms: cfg.max_silence_ms };
    if (this.settingsDirty.barge_in) rush.barge_in = { min_ms: cfg.barge_min_ms };
    if (this.settingsDirty.vad) rush.vad = { threshold_db: cfg.vad_threshold_db };
    if (this.settingsDirty.tools) rush.tools = { web_search: cfg.web_search };
    if (Object.keys(rush).length) session.rush = rush;
    if (Object.keys(session).length) this.client.send('session.update', { session });
  }

  // ---- server events -----------------------------------------------------------------------
  wire(client) {
    client.on('rush.state', (e) => this.setDuplex(e.state, e.cause));

    client.on('rush.turn', (e) => {
      if (e.phase === 'start') {
        this.turnId = e.turn_id;
        if (e.merged_from) this.chat.continueTurn(e.merged_from, e.turn_id);
        else this.chat.startTurn(e.turn_id);
        if (e.merged_from && this.exchange.turn && this.exchange.turn.id === e.merged_from) {
          // The user kept talking right after Rush began: the earlier turn continues.
          this.exchange.turn.id = e.turn_id;
          this.exchange.reopenTurn(e.turn_id);
        } else {
          this.exchange.startTurn(e.turn_id);
        }
      } else if (e.phase === 'end') {
        this.exchange.endTurn(e.turn_id, e.utterance_ms || 0);
        this.chat.endTurn(e);
        this.inspector.onTurnEnd(e);
        this.inspector.timeline.addMarker(e.at_ms, 'end', { semantic: '语义结束', silence: '静音结束', max_length: '长度上限' }[e.cause] || `${e.cause} 结束`);
      } else if (e.phase === 'abandoned') {
        this.exchange.abandonTurn(e.turn_id);
        this.chat.abandonTurn(e.turn_id, e.cause);
        if (this.turnId === e.turn_id) this.turnId = null;
        if (e.cause === 'echo_rejected') this.inspector.timeline.addMarker(e.at_ms, 'end', '已忽略回声');
      }
    });

    client.on('session.input_transcript.delta', (e) => {
      this.exchange.addInputTranscript(e.turn_id, e.delta || '');
      this.chat.turnText(e.turn_id, e.delta || '');
    });

    client.on('rush.tool', (e) => {
      const toolLabel = e.name === 'deep_think' ? '深度思考' : (e.name === 'web_search' || !e.name ? '联网搜索' : e.name);
      if (e.phase === 'started') {
        this.flashState(`正在${toolLabel}…`, 4000);
      } else if (e.phase === 'done') {
        if (e.error) this.toast(`${toolLabel}失败，已告诉你没查到。`);
        else if (e.sources && e.sources.length) this.flashState(`已${toolLabel} · ${e.sources.length} 个来源`, 2600);
        else this.flashState(`已${toolLabel}`, 2600);
      } else if (e.phase === 'unavailable') {
        this.flashState(`${toolLabel}未开启`, 2600);
      }
      this.chat.tool(e);
      this.inspector.onTool(e);
    });

    client.on('rush.response', (e) => {
      const id = e.response_id;
      if (e.phase === 'started') {
        this.currentResponse = id;
        this.exchange.startResponse(id);
        this.chat.startReply(e);
      } else if (e.phase === 'first_audio' || e.phase === 'first_text') {
        if (e.latency_ms != null) {
          this.el.latency.hidden = false;
          this.el.latencyLabel.textContent = e.phase === 'first_text' ? '说完→出字' : '说完→出声';
          this.el.latencyVal.textContent = `${Math.round(e.latency_ms)} ms`;
        }
        this.chat.firstOut(e);
      } else if (e.phase === 'done') {
        this.exchange.finishResponse(id, e.text);
        this.chat.finish(e);
      } else if (e.phase === 'interrupted') {
        if (this.resumed.has(id)) this.exchange.startResponse(`${id}:void`);
        else this.exchange.interrupt(id, e.spoken_text || '', e.unspoken_text || '');
        this.chat.interrupt(e);
      }
      this.inspector.onResponse(e);
    });

    client.on('session.output_transcript.delta', (e) => {
      const id = e.response_id || this.currentResponse;
      if (!e.text_only) this.exchange.addTranscript(id, e.delta || '', e.start_ms, e.end_ms);
      this.chat.append(id, e.delta || '');
    });

    client.on('session.output_audio.delta', (e) => {
      const id = e.response_id || this.currentResponse;
      if (this.cancelled.has(id) || !e.delta) return;
      const seg = this.audio.play(bytesFromBase64(e.delta));
      this.exchange.addAudio(id, seg.start, seg.end, e.start_ms, e.end_ms);
      this.inspector.timeline.addRush(e.start_ms, e.end_ms, seg.rms);
    });
    client.on('rush.producer', (e) => {
      this.inspector.onProducer(e);
      if (e.phase === 'ready') {
        const el = $('[data-producer-brief]');
        if (el) el.textContent = `${e.producer_model || 'rush-0.3b'} (${Math.round(e.latency_ms || 0)}ms · ${e.producer_source || 'llm'}): ${(e.hint_preview || '').replace(/\n/g, ' ').slice(0, 64)}`;
      }
    });
    client.on('rush.cartridge.updated', (e) => {
      const el = $('[data-cartridge-status]');
      if (el) el.textContent = `已挂 ${(e.mounted || []).length} 张 · max |cos| = ${e.max_orth_cos ?? 0}`;
    });
    client.on('rush.autoscale.updated', (e) => {
      if (this.inspector.anchorScaleSel && e.active_scale) this.inspector.anchorScaleSel.value = e.active_scale;
    });
    client.on('rush.anchor.updated', (e) => {
      this.inspector.timeline.onAnchorSwap(e);
      if (e.model_id) this.modelId = e.model_id;
      const mode = e.mode || 'anchor_producer';
      const scale = String(e.scale || '2b').toLowerCase();
      this.anchorPreset = { mode, scale, producer_backend: e.producer_backend || 'rush-0.3b' };
      this.inspector.timeline.setProducerEnabled(mode !== 'single');
      if (this.inspector.anchorModeSel) {
        this.inspector.anchorModeSel.value = (mode === 'anchor_producer' && scale === '0.3b' && e.producer_backend === 'rush-0.3b') ? 'dual_03b' : mode;
      }
      if (this.inspector.anchorScaleSel) this.inspector.anchorScaleSel.value = scale;
      if (this.el.modelPill) {
        this.el.modelPill.textContent = this._formatAnchorPill(mode, scale, e.producer_backend);
      }
      const briefEl = $('[data-producer-brief]');
      if (briefEl && mode === 'single') briefEl.textContent = '编导已关闭 (单主播对照模式)';
      if (this.inspector.anchorStatusEl) {
        const kv = e.persistent_kv ? 'Persistent KV' : 'Ephemeral KV';
        this.inspector.anchorStatusEl.textContent = `${e.hint_mode} · ${kv} · ${e.producer_status || 'idle'} (${e.swap_ms}ms · ${e.history_turns ?? 0}t)`;
      }
    });

    client.on('rush.interrupt', (e) => {
      const tl = this.inspector.timeline;
      if (e.kind === 'barge_in' || e.kind === 'cancel' || e.kind === 'resume') {
        if (e.response_id) this.cancelled.add(e.response_id);
        this.audio.flush();
        tl.truncateRush(e.at_ms);
      }
      if (e.kind === 'barge_in') {
        this.orb.pulse();
        tl.addMarker(e.at_ms, 'barge_in', '打断');
      } else if (e.kind === 'cancel') {
        tl.addMarker(e.at_ms, 'cancel', '已取消');
      } else if (e.kind === 'resume') {
        // The user kept talking before Rush made a sound: the reply is dropped and the turn continues.
        if (e.response_id) this.resumed.add(e.response_id);
        this.exchange.startResponse(`${e.response_id || 'resume'}:void`);
        this.exchange.reopenTurn(e.turn_id || this.turnId);
        this.chat.startTurn(e.turn_id || this.turnId);
        tl.addMarker(e.at_ms, 'end', '你继续说');
      } else if (e.kind === 'backchannel') {
        this.orb.ripple();
        tl.addMarker(e.at_ms, 'backchannel', '附和');
        this.flashState('附和，Rush 继续说', 1100);
      }
      this.inspector.onInterrupt(e);
    });

    client.on('rush.tick', (e) => this.inspector.onTick(e));
    client.on('rush.metrics', (e) => this.inspector.onMetrics(e));
    client.on('session.usage.updated', (e) => this.inspector.onUsage(e));
    client.on('session.updated', (e) => {
      this.inspector.applySession(e.session);
      this.cfg = { ...this.inspector.cfg };
    });
    client.on('session.input_audio.muted', () => {});
    client.on('error', (e) => {
      const err = e.error || {};
      if (this.session === 'live') this.toast(err.message || `服务端错误：${err.code || '未知'}`);
    });
    client.on('session.closed', (e) => {
      if (this.session === 'live' && e.reason && e.reason !== 'close_requested') {
        this.toast(`服务端结束了对话（${e.reason}）。`);
        this.teardown();
      }
    });
    client.on('client.socket_closed', (e) => {
      if (this.client === client && this.session === 'live') {
        this.toast('与 Rush Live 的连接已断开。');
        this.teardown();
      }
    });
  }

  // ---- animation frame ----------------------------------------------------------------------
  frame() {
    requestAnimationFrame(this.frame);
    const a = this.audio;
    this.orb.setLevels(rmsToLevel(a.inRms), rmsToLevel(a.outRms));
    if (a.ready) this.exchange.update(a.played, a.queued);
    if (this.session !== 'live') a.inRms *= 0.9;
  }
}

window.rushLive = new App();
