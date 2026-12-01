// Rush Live — the exchange: the user's line and Rush's caption, revealed in sync with
// what the player has actually played. Transcript deltas and audio deltas share the
// session timeline (start_ms/end_ms), so playback position maps straight onto text.

const BARS = 22;

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

export class Exchange {
  constructor(root) {
    this.root = root;
    this.youEl = root.querySelector('[data-you]');
    this.capWrap = root.querySelector('[data-caption-wrap]');
    this.capEl = root.querySelector('[data-caption]');
    this.srEl = root.querySelector('[data-sr]');
    this.resp = null;
    this.turn = null;
    this.levels = [];
  }

  // ---- user line -------------------------------------------------------------
  startTurn(turnId) {
    this.turn = { id: turnId, text: '', durationMs: null, typed: false };
    this.levels = [];
    this._fadeOldCaption();
    this.youEl.replaceChildren();
    const cap = el('span', 'capsule capsule--live');
    const wave = el('span', 'capsule__wave');
    for (let i = 0; i < BARS; i++) wave.appendChild(el('i'));
    cap.appendChild(wave);
    cap.appendChild(el('span', 'capsule__label', '你'));
    this.youEl.appendChild(cap);
    this.youEl.dataset.state = 'live';
  }

  pushLevel(level) {
    if (!this.turn || this.turn.durationMs != null || this.turn.typed) return;
    this.levels.push(level);
    const bars = this.youEl.querySelectorAll('.capsule__wave i');
    if (!bars.length) return;
    const start = Math.max(0, this.levels.length - bars.length);
    bars.forEach((b, i) => {
      const v = this.levels[start + i] ?? 0;
      b.style.transform = `scaleY(${(0.12 + v * 0.88).toFixed(3)})`;
    });
  }

  endTurn(turnId, utteranceMs) {
    if (!this.turn || this.turn.id !== turnId) return;
    this.turn.durationMs = utteranceMs;
    if (this.turn.text) return;
    // Freeze the capsule as a summary of the whole utterance.
    const bars = this.youEl.querySelectorAll('.capsule__wave i');
    const lv = this.levels;
    bars.forEach((b, i) => {
      const a = Math.floor((i / bars.length) * lv.length);
      const z = Math.max(a + 1, Math.floor(((i + 1) / bars.length) * lv.length));
      let m = 0;
      for (let k = a; k < z && k < lv.length; k++) m = Math.max(m, lv[k]);
      b.style.transform = `scaleY(${(0.12 + m * 0.88).toFixed(3)})`;
    });
    const cap = this.youEl.querySelector('.capsule');
    if (cap) {
      cap.classList.remove('capsule--live');
      const label = cap.querySelector('.capsule__label');
      if (label) label.textContent = `你 · ${(utteranceMs / 1000).toFixed(1)} 秒`;
    }
    this.youEl.dataset.state = 'done';
  }

  // The turn was ended, then the user kept talking before Rush spoke: continue it live.
  reopenTurn(turnId) {
    if (!this.turn || (turnId && this.turn.id && this.turn.id !== turnId)) {
      this.startTurn(turnId);
      return;
    }
    this.turn.durationMs = null;
    if (this.turn.text) return;
    const cap = this.youEl.querySelector('.capsule');
    if (cap) {
      cap.classList.add('capsule--live');
      const label = cap.querySelector('.capsule__label');
      if (label) label.textContent = '你';
    }
    this.youEl.dataset.state = 'live';
  }

  abandonTurn(turnId) {
    if (!this.turn || this.turn.id !== turnId) return;
    this.youEl.dataset.state = 'gone';
    this.turn = null;
  }

  addInputTranscript(turnId, delta) {
    if (!this.turn || (turnId && this.turn.id !== turnId)) return;
    const first = !this.turn.text;
    this.turn.text += delta;
    if (first) {
      this.youEl.replaceChildren(el('span', 'you__text'));
      this.youEl.dataset.state = 'text';
    }
    const t = this.youEl.querySelector('.you__text');
    if (t) t.textContent = this.turn.text;
  }

  typedTurn(text) {
    this.turn = { id: null, text, durationMs: 0, typed: true };
    this._fadeOldCaption();
    const t = el('span', 'you__text you__text--typed');
    t.innerHTML = '<svg class="you__kb" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6.5" width="18" height="11" rx="2.6"/><path d="M7 10h.01M10 10h.01M13 10h.01M16 10h.01M8 14h8"/></svg>';
    t.appendChild(document.createTextNode(text));
    t.setAttribute('aria-label', `你输入了：${text}`);
    this.youEl.replaceChildren(t);
    this.youEl.dataset.state = 'text';
  }

  // ---- Rush caption ------------------------------------------------------------
  startResponse(id) {
    this.resp = { id, deltas: [], segs: [], revealed: 0, chars: [], cut: null, done: false, total: 0, doneAt: 0 };
    this.capEl.replaceChildren();
    this.capWrap.scrollTop = 0;
    this.capWrap.dataset.state = 'live';
  }

  addTranscript(id, text, t0, t1) {
    const r = this.resp;
    if (!r || r.id !== id || r.cut != null) return;
    const frag = document.createDocumentFragment();
    const spans = [];
    for (const ch of Array.from(text)) {
      const s = el('span', 'ch', ch);
      spans.push(s);
      frag.appendChild(s);
    }
    this.capEl.appendChild(frag);
    const hasTiming = Number.isFinite(t0) && Number.isFinite(t1) && t1 > t0;
    r.deltas.push({ text, t0: hasTiming ? t0 : -Infinity, t1: hasTiming ? t1 : -Infinity, n: spans.length, base: r.chars.length });
    r.chars.push(...spans);
    r.total = r.chars.length;
  }

  addAudio(id, p0, p1, t0, t1) {
    const r = this.resp;
    if (!r || r.id !== id) return;
    r.segs.push({ p0, p1, t0, t1 });
  }

  shiftAudio(from, shift) {
    const r = this.resp;
    if (!r || !shift) return;
    for (const s of r.segs) {
      if (s.p0 >= from) { s.p0 += shift; s.p1 += shift; }
    }
  }

  // Session-timeline position of the play head inside the current response.
  positionMs(played) {
    const r = this.resp;
    if (!r || !r.segs.length) return -Infinity;
    if (played < r.segs[0].p0) return -Infinity;
    for (let i = r.segs.length - 1; i >= 0; i--) {
      const s = r.segs[i];
      if (played >= s.p0) {
        if (played >= s.p1) return s.t1;
        return s.t0 + ((played - s.p0) / Math.max(1, s.p1 - s.p0)) * (s.t1 - s.t0);
      }
    }
    return -Infinity;
  }

  update(played, queued) {
    const r = this.resp;
    if (!r || r.cut != null) return;
    const pos = this.positionMs(played);
    let count = 0;
    for (const d of r.deltas) {
      if (pos >= d.t1) { count = d.base + d.n; continue; }
      if (pos > d.t0) count = d.base + Math.floor(d.n * ((pos - d.t0) / (d.t1 - d.t0)));
      break;
    }
    // Safety: once the reply is done and nothing is left to play, show everything.
    if (r.done && queued === 0 && performance.now() - r.doneAt > 400) count = r.total;
    if (count > r.revealed) {
      for (let i = r.revealed; i < count; i++) r.chars[i].classList.add('on');
      r.revealed = count;
      this._follow(r.chars[count - 1]);
    }
  }

  finishResponse(id, fullText) {
    const r = this.resp;
    if (!r || r.id !== id) return;
    r.done = true;
    r.doneAt = performance.now();
    if (this.srEl && fullText) this.srEl.textContent = fullText;
  }

  interrupt(id, spoken, unspoken) {
    const r = this.resp;
    if (!r || r.id !== id) return;
    r.cut = spoken.length;
    this.capEl.replaceChildren();
    const said = el('span', 'said');
    for (const ch of Array.from(spoken)) said.appendChild(el('span', 'ch on', ch));
    this.capEl.appendChild(said);
    if (unspoken) this.capEl.appendChild(el('span', 'unsaid', unspoken));
    this.capWrap.dataset.state = 'cut';
    const last = said.lastElementChild;
    if (last) this._follow(last);
    if (this.srEl) this.srEl.textContent = spoken ? `${spoken} (interrupted)` : '(interrupted)';
  }

  clear() {
    this.resp = null;
    this.turn = null;
    this.youEl.replaceChildren();
    this.capEl.replaceChildren();
    this.youEl.dataset.state = 'gone';
    this.capWrap.dataset.state = 'idle';
  }

  _fadeOldCaption() {
    // A finished reply steps back when the user starts a new turn. An interrupted reply
    // stays readable (struck remainder) until Rush's next reply replaces it.
    if (this.resp && this.resp.done && this.resp.cut == null) {
      this.capWrap.dataset.state = 'old';
    }
  }

  _follow(span) {
    if (!span) return;
    const wrap = this.capWrap;
    const bottom = span.offsetTop + span.offsetHeight;
    const target = Math.max(0, bottom - wrap.clientHeight + 4);
    if (Math.abs(wrap.scrollTop - target) > 2) wrap.scrollTo({ top: target, behavior: 'smooth' });
  }
}
