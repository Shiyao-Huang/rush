// Rush Live — conversation log. Every turn with its words and the numbers behind it: how the end of your turn
// was decided, how fast Rush answered, how fast it decoded, why the reply stopped. Shown in place of the orb in
// text-only mode; it also keeps the history in voice mode, so switching modes never loses the conversation.

const CAUSE = { semantic: '语义判定', silence: '静音兜底', max_length: '长度上限' };
const STOP = {
  eot: '回答完毕', max_tokens: '词元上限', max_sentences: '句数上限', concise: '口语长度上限',
  repetition: '重复保护', cancelled: '已取消', unknown: '结束',
};
const CUT = { resume: '你还在说，已撤回', barge_in: '你打断了', cancel: '已取消', superseded: '被新回复取代' };
const WAVE_BARS = 14;

export const fmtMs = (v) => (v == null || Number.isNaN(v) ? null : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

/** "首字 2 ms · 预解码提前 341 ms · 58 tok/s · 97 字 · 回答完毕" */
export function replyMetricsLine(m, end) {
  const bits = [];
  if (m) {
    if (m.first_text_ms != null) bits.push(`首字 ${fmtMs(m.first_text_ms)}`);
    if (m.first_audio_ms != null) bits.push(`首声 ${fmtMs(m.first_audio_ms)}`);
    if (m.spec_lead_ms != null) bits.push(`预解码提前 ${fmtMs(m.spec_lead_ms)}`);
    else if (m.first_token_ms != null) bits.push(`首词元 ${fmtMs(m.first_token_ms)}`);
    if (m.decode_tps != null) bits.push(`${Math.round(m.decode_tps)} tok/s`);
    if (m.chars) bits.push(`${m.chars} 字`);
    if (m.tts_ttfb_ms != null) bits.push(`合成首包 ${fmtMs(m.tts_ttfb_ms)}`);
  }
  if (end) bits.push(end);
  return bits.join(' · ');
}

export function turnMetricsLine(e) {
  const bits = [`说了 ${((e.utterance_ms || 0) / 1000).toFixed(1)} s`, CAUSE[e.cause] || e.cause];
  if (e.p_speak != null) bits.push(`P ${Number(e.p_speak).toFixed(2)}`);
  if (e.silence_ms != null) bits.push(`停顿 ${fmtMs(e.silence_ms)}`);
  if (e.decide_ms != null) bits.push(`判定 ${fmtMs(e.decide_ms)}`);
  return bits.join(' · ');
}

export const stopLabel = (stop) => STOP[stop] || stop || '';
export const cutLabel = (reason) => CUT[reason] || '被打断';

export class ChatLog {
  constructor(root) {
    this.root = root;
    this.list = root.querySelector('[data-chat-list]');
    this.empty = root.querySelector('[data-chat-empty]');
    this.turns = new Map(); // turn_id -> { li, bubble, meta, text, levels }
    this.replies = new Map(); // response_id -> { li, bubble, meta, tool, text, textNode, firstOut }
    this.stick = true;
    root.addEventListener('scroll', () => {
      this.stick = root.scrollHeight - root.scrollTop - root.clientHeight < 56;
    }, { passive: true });
    this._empty();
  }

  clear() {
    this.list.replaceChildren();
    this.turns.clear();
    this.replies.clear();
    this.stick = true;
    this._empty();
  }

  _empty() {
    if (this.empty) this.empty.hidden = this.list.children.length > 0;
  }

  _scroll() {
    if (!this.stick) return;
    cancelAnimationFrame(this._raf);
    this._raf = requestAnimationFrame(() => { this.root.scrollTop = this.root.scrollHeight; });
  }

  // ---- you --------------------------------------------------------------------------------
  _turn(turnId, create = true) {
    let t = this.turns.get(turnId);
    if (!t && create && turnId) {
      const li = el('li', 'msg msg--you');
      li.dataset.turn = turnId;
      const bubble = el('div', 'msg__bubble');
      const meta = el('div', 'msg__meta');
      li.append(bubble, meta);
      this.list.appendChild(li);
      t = { li, bubble, meta, text: '', levels: null };
      this.turns.set(turnId, t);
      this._empty();
    }
    return t;
  }

  _listening(t) {
    const wave = el('span', 'msg__wave');
    for (let i = 0; i < WAVE_BARS; i++) wave.appendChild(el('i'));
    t.bubble.replaceChildren(wave, el('span', 'msg__hint', '正在听…'));
    t.levels = [];
  }

  startTurn(turnId) {
    const t = this._turn(turnId);
    if (!t) return;
    t.li.dataset.state = 'live';
    t.meta.textContent = '';
    if (!t.text) this._listening(t);
    this._scroll();
  }

  /** The user kept talking right after Rush began: the same bubble continues under the new turn id. */
  continueTurn(fromId, toId) {
    const t = this.turns.get(fromId);
    if (!t) {
      this.startTurn(toId);
      return;
    }
    this.turns.delete(fromId);
    this.turns.set(toId, t);
    t.li.dataset.turn = toId;
    t.li.dataset.state = 'live';
    t.meta.textContent = '';
    t.text = '';
    this._listening(t);
    this.list.appendChild(t.li); // after the retracted reply
    this._scroll();
  }

  pushLevel(turnId, level) {
    const t = this.turns.get(turnId);
    if (!t || !t.levels) return;
    t.levels.push(level);
    const bars = t.bubble.querySelectorAll('.msg__wave i');
    const start = Math.max(0, t.levels.length - bars.length);
    bars.forEach((b, i) => { b.style.transform = `scaleY(${(0.15 + (t.levels[start + i] ?? 0) * 0.85).toFixed(3)})`; });
  }

  turnText(turnId, text) {
    const t = this._turn(turnId, false);
    if (!t || !text) return;
    t.text = text;
    t.levels = null;
    t.bubble.replaceChildren(document.createTextNode(text));
    this._scroll();
  }

  endTurn(e) {
    const t = this._turn(e.turn_id);
    if (!t) return;
    t.li.dataset.state = 'ended';
    if (!t.text) {
      t.levels = null;
      t.bubble.replaceChildren(el('span', 'msg__hint', `语音 ${((e.utterance_ms || 0) / 1000).toFixed(1)} 秒`));
    }
    t.meta.textContent = turnMetricsLine(e);
  }

  abandonTurn(turnId, cause) {
    const t = this.turns.get(turnId);
    if (!t) return;
    if (cause === 'stop_command') {
      t.li.dataset.state = 'ended';
      t.meta.textContent = '停止指令：Rush 保持安静';
      return;
    }
    t.li.remove(); // too short / echo: not a turn
    this.turns.delete(turnId);
    this._empty();
  }

  typedTurn(text) {
    const t = this._turn(`typed_${Date.now()}`);
    t.text = text;
    t.bubble.textContent = text;
    t.li.dataset.state = 'ended';
    t.meta.textContent = '打字输入';
    this._scroll();
  }

  // ---- Rush -------------------------------------------------------------------------------
  _reply(id, create = true) {
    let r = this.replies.get(id);
    if (!r && create && id) {
      const li = el('li', 'msg msg--rush');
      li.dataset.resp = id;
      const tool = el('div', 'msg__tool');
      tool.hidden = true;
      const bubble = el('div', 'msg__bubble');
      const meta = el('div', 'msg__meta');
      li.append(tool, bubble, meta);
      this.list.appendChild(li);
      r = { li, bubble, meta, tool, text: '', textNode: null, firstOut: null };
      this.replies.set(id, r);
      this._empty();
    }
    return r;
  }

  startReply(e) {
    const r = this._reply(e.response_id);
    if (!r) return;
    r.li.dataset.state = 'pending';
    if (!r.text) r.bubble.replaceChildren(el('span', 'msg__dots', ''));
    this._scroll();
  }

  append(id, delta) {
    if (!delta) return;
    const r = this._reply(id);
    if (!r) return;
    if (!r.textNode) {
      r.textNode = document.createTextNode('');
      r.bubble.replaceChildren(r.textNode);
    }
    r.text += delta;
    r.textNode.data = r.text;
    r.li.dataset.state = 'streaming';
    this._scroll();
  }

  firstOut(e) {
    const r = this._reply(e.response_id, false);
    if (!r) return;
    r.firstOut = { kind: e.phase === 'first_text' ? '首字' : '首声', ms: e.latency_ms };
    if (!r.li.dataset.done) r.meta.textContent = `${r.firstOut.kind} ${fmtMs(r.firstOut.ms)}`;
  }

  tool(e) {
    const r = this._reply(e.response_id);
    if (!r) return;
    r.tool.hidden = false;
    const label = e.name === 'deep_think' ? '深度思考' : (e.name === 'web_search' || !e.name ? '联网搜索' : e.name);
    if (e.phase === 'started') {
      r.tool.dataset.state = 'busy';
      r.tool.textContent = `${label}${e.query ? `「${e.query}」` : ''}…`;
    } else if (e.phase === 'done') {
      r.tool.dataset.state = e.error ? 'error' : 'done';
      if (e.error) {
        r.tool.textContent = `${label}失败`;
      } else {
        const parts = [`已${label}`];
        if (e.sources && e.sources.length) parts.push(`${e.sources.length} 个来源`);
        if (e.search_ms != null) parts.push(`搜索 ${fmtMs(e.search_ms)}`);
        if (e.answer_ms != null) parts.push(`${e.model || 'GLM'} ${fmtMs(e.answer_ms)}`);
        r.tool.textContent = parts.join(' · ');
      }
    } else if (e.phase === 'unavailable') {
      r.tool.dataset.state = 'off';
      r.tool.textContent = `${label}未开启`;
    }
  }

  finish(e) {
    const r = this._reply(e.response_id);
    if (!r) return;
    if (e.text && e.text !== r.text) {
      r.text = e.text;
      r.textNode = document.createTextNode(e.text);
      r.bubble.replaceChildren(r.textNode);
    }
    if (!r.text) r.bubble.replaceChildren(el('span', 'msg__hint', '（没有可说的内容）'));
    r.li.dataset.state = 'done';
    r.li.dataset.done = '';
    r.meta.textContent = replyMetricsLine(e.metrics, stopLabel(e.stop));
    this._scroll();
  }

  interrupt(e) {
    const r = this.replies.get(e.response_id);
    if (!r) return;
    const shown = e.spoken_text || r.text;
    if (e.reason === 'resume' && !shown) { // dropped before anything appeared: not part of the conversation
      r.li.remove();
      this.replies.delete(e.response_id);
      this._empty();
      return;
    }
    r.li.dataset.state = 'cut';
    r.li.dataset.done = '';
    if (shown && shown !== r.text) {
      r.text = shown;
      r.textNode = document.createTextNode(shown);
      r.bubble.replaceChildren(r.textNode);
    }
    if (!r.text) r.bubble.replaceChildren(el('span', 'msg__hint', '（还没出声就被打断）'));
    r.meta.textContent = replyMetricsLine(e.metrics, cutLabel(e.reason));
  }
}
