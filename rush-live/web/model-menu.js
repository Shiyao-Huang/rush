// Rush Live — model menu: pick the model you talk to, and load / unload each model (its memory) with a switch.
// Everything shown comes from GET /v1/models; actions call POST /v1/models/{id}/load|unload.
import { prettyModelName } from './inspector.js';

const fmtMB = (mb) => (mb == null ? '' : mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`);

function subtitle(m) {
  const st = m.stack || {};
  if (st.note) return st.note;
  const base = st.base && st.base.name ? st.base.name : '';
  const ans = st.router ? '中英双专家回答（MoE）'
    : st.adapters && st.adapters.answer ? String(st.adapters.answer.source || '').replace(/_ckpt\.pt$/, '') : '';
  return [base, ans].filter(Boolean).join(' · ');
}

export class ModelMenu {
  /** opts: { button, menu, activeId(): string, isLive(): bool, onSelect(id), onModels(payload), toast(msg) } */
  constructor(opts) {
    Object.assign(this, opts);
    this.models = [];
    this.runtime = null;
    this.busy = new Map(); // id -> 'loading' | 'unloading'
    this.button.addEventListener('click', (e) => { e.stopPropagation(); this.toggle(); });
    document.addEventListener('pointerdown', (e) => {
      if (!this.menu.hidden && !this.menu.contains(e.target) && !this.button.contains(e.target)) this.close();
    });
    document.addEventListener('keydown', (e) => {
      if (this.menu.hidden) return;
      if (e.key === 'Escape') { e.preventDefault(); this.close(); this.button.focus(); }
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const rows = [...this.menu.querySelectorAll('.mm-row')];
        const i = rows.indexOf(document.activeElement);
        const next = rows[(i + (e.key === 'ArrowDown' ? 1 : rows.length - 1)) % rows.length] || rows[0];
        if (next) next.focus();
      }
    });
    window.addEventListener('resize', () => { if (!this.menu.hidden) this.position(); });
  }

  set(payload) {
    const before = new Map(this.models.map((m) => [m.id, m.download && m.download.state]));
    this.models = (payload && payload.data) || [];
    for (const m of this.models) {
      const was = before.get(m.id);
      const now = m.download && m.download.state;
      if ((was === 'downloading' || was === 'starting') && now === 'done') this.toast(`${prettyModelName(m)} 下载完成，可以加载了。`);
      if ((was === 'downloading' || was === 'starting') && now === 'failed') this.toast(`${prettyModelName(m)} 下载失败：${m.download.error || ''}`);
    }
    const active = this.models.some((m) => m.download && (m.download.state === 'downloading' || m.download.state === 'starting'));
    clearTimeout(this._dlPoll);
    if (active && this.menu.hidden) this._dlPoll = setTimeout(() => this.refresh(), 2000);
    this.runtime = (payload && payload.runtime) || null;
    this.render();
    if (this.onModels) this.onModels(payload);
  }

  async refresh() {
    try {
      const r = await fetch('/v1/models', { cache: 'no-store' });
      if (r.ok) this.set(await r.json());
    } catch (_) { /* offline: keep the last list */ }
    return this.models;
  }

  open() {
    this.menu.hidden = false;
    this.button.setAttribute('aria-expanded', 'true');
    this.position();
    this.render();
    this.refresh();
    clearInterval(this._poll);
    this._poll = setInterval(() => this.refresh(), 2000);
    requestAnimationFrame(() => {
      this.menu.dataset.open = 'true';
      const sel = this.menu.querySelector('.mm-row[aria-selected="true"]') || this.menu.querySelector('.mm-row');
      if (sel) sel.focus({ preventScroll: true });
    });
  }

  close() {
    clearInterval(this._poll);
    this.menu.dataset.open = 'false';
    this.button.setAttribute('aria-expanded', 'false');
    this.menu.hidden = true;
  }

  toggle() { if (this.menu.hidden) this.open(); else this.close(); }

  position() {
    const r = this.button.getBoundingClientRect();
    const w = Math.min(380, window.innerWidth - 24);
    this.menu.style.width = `${w}px`;
    this.menu.style.top = `${Math.round(r.bottom + 8)}px`;
    this.menu.style.left = `${Math.round(Math.max(12, Math.min(r.left, window.innerWidth - w - 12)))}px`;
  }

  stateOf(m) {
    const busy = this.busy.get(m.id);
    if (busy === 'loading' || m.state === 'loading') return { cls: 'loading', label: '加载中…' };
    if (busy === 'unloading') return { cls: 'loading', label: '卸载中…' };
    if (m.loaded) return { cls: 'loaded', label: ['已加载', fmtMB(m.weights_mb)].filter(Boolean).join(' · ') };
    const d = m.download;
    if (d && (d.state === 'starting' || d.state === 'downloading')) {
      const pct = d.bytes_total ? Math.floor((100 * d.bytes_done) / d.bytes_total) : 0;
      const speed = d.bytes_per_s ? ` · ${fmtMB(d.bytes_per_s / 1048576)}/s` : '';
      return { cls: 'downloading', label: `下载中 ${pct}%${speed}`, pct };
    }
    if (m.available === false) {
      if (d && d.state === 'failed') return { cls: 'missing', label: '下载失败', error: d.error };
      if (m.downloadable) return { cls: 'missing', label: `未下载 · ${fmtMB((m.download_bytes || 0) / 1048576)}` };
      return { cls: 'missing', label: '未下载' };
    }
    return { cls: 'unloaded', label: m.installed ? '未加载 · 已下载' : '未加载' };
  }

  render() {
    if (this.menu.hidden) return;
    const active = this.activeId();
    const live = this.isLive();
    const head = document.createElement('div');
    head.className = 'mm-head';
    head.innerHTML = '<span class="mm-title">前后台协同热切换（免重启）</span>';
    const mem = document.createElement('span');
    mem.className = 'mm-mem';
    const loaded = this.models.filter((m) => m.loaded).length;
    mem.textContent = this.runtime && this.runtime.mem_mb != null
      ? `已加载 ${loaded} 个 · 显存 ${fmtMB(this.runtime.mem_mb)}` : `已加载 ${loaded} 个`;
    head.appendChild(mem);

    const presetsWrap = document.createElement('div');
    presetsWrap.className = 'mm-presets';
    presetsWrap.style.cssText = 'display:flex;flex-direction:column;gap:4px;padding:6px 10px 8px;border-bottom:1px solid var(--hairline,rgba(255,255,255,.08));';
    const curAnchor = (this.getAnchorState && this.getAnchorState()) || { mode: 'anchor_producer', scale: '2b' };
    const presets = [
      { id: '2b_pi', label: '2B 主播 + pi Harness 编导', mode: 'anchor_producer', scale: '2b', modelId: 'async-v3-2b-mlx', producer_backend: 'pi-harness' },
      { id: '2b_2b', label: '2B 主播 + 2B 编导（默认）', mode: 'anchor_producer', scale: '2b', modelId: 'async-v3-2b-mlx', producer_backend: 'async-v3-2b-mlx' },
      { id: '03b_2b', label: '0.3B 快前台 + 2B 大后台编导', mode: 'anchor_producer', scale: '0.3b', modelId: 'rush-0.3b', producer_backend: 'async-v3-2b-mlx' },
      { id: 'dual_03b', label: 'Dual-0.3B（0.3B 主播 + 0.3B 编导）', mode: 'dual_03b', scale: '0.3b', modelId: 'rush-0.3b', producer_backend: 'rush-0.3b' },
      { id: '08b_2b', label: 'Rush-0.8B 主播 + 2B 编导', mode: 'anchor_producer', scale: '0.8b', modelId: 'rush-0.8b', producer_backend: 'async-v3-2b-mlx' },
      { id: '4b_2b', label: 'Rush-4B 主播 + 2B 编导', mode: 'anchor_producer', scale: '4b', modelId: 'rush-4b', producer_backend: 'async-v3-2b-mlx' },
      { id: 'single_2b', label: '2B 单主播（无编导对照）', mode: 'single', scale: '2b', modelId: 'async-v3-2b-mlx', producer_backend: 'rule' },
      { id: 'single_03b', label: '0.3B 单主播（无编导对照）', mode: 'single', scale: '0.3b', modelId: 'rush-0.3b', producer_backend: 'rule' },
    ];
    for (const p of presets) {
      const mInfo = p.modelId ? this.models.find((x) => x.id === p.modelId) : null;
      const missing = !!(mInfo && mInfo.state === 'missing');
      const isCur = (p.mode === 'single' && curAnchor.mode === 'single' && curAnchor.scale === p.scale)
        || (p.mode === 'dual_03b' && curAnchor.mode === 'dual_03b')
        || (p.mode === 'anchor_producer' && curAnchor.mode === 'anchor_producer' && curAnchor.scale === p.scale && (curAnchor.producer_backend || 'async-v3-2b-mlx') === p.producer_backend);
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'mm-row';
      b.dataset.preset = p.id;
      b.disabled = missing;
      b.setAttribute('aria-selected', String(isCur));
      b.style.cssText = 'width:100%;text-align:left;padding:6px 8px;border-radius:8px;font-size:12.5px;display:flex;justify-content:space-between;align-items:center;';
      const badge = missing ? '未下载' : (isCur ? '当前' : (mInfo && mInfo.loaded ? '热切' : '加载并切'));
      b.innerHTML = `<span>${p.label}</span><span style="opacity:.65;font-size:11px;">${badge}</span>`;
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        if (missing) return;
        if (this.onAnchorPreset) this.onAnchorPreset(p);
        this.close();
      });
      presetsWrap.appendChild(b);
    }

    const list = document.createElement('div');
    list.className = 'mm-list';
    list.setAttribute('role', 'listbox');
    list.setAttribute('aria-label', '模型');
    for (const m of this.models) {
      const st = this.stateOf(m);
      const inUse = live && m.id === active;
      const row = document.createElement('div');
      row.className = 'mm-row';
      row.dataset.id = m.id;
      row.dataset.state = st.cls;
      row.tabIndex = 0;
      row.setAttribute('role', 'option');
      row.setAttribute('aria-selected', String(m.id === active));
      row.innerHTML = `
        <svg class="mm-check" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>
        <span class="mm-text"><span class="mm-name"></span><span class="mm-sub"></span></span>
        <span class="mm-state"><i aria-hidden="true"></i><span></span></span>
        <label class="switch mm-switch"><input type="checkbox"><span class="switch__track" aria-hidden="true"></span></label>`;
      row.querySelector('.mm-name').textContent = prettyModelName(m);
      row.querySelector('.mm-sub').textContent = subtitle(m);
      row.querySelector('.mm-state span').textContent = inUse ? `${st.label} · 使用中` : st.label;
      if (st.error) row.querySelector('.mm-state').title = st.error;
      if (st.cls === 'missing' || st.cls === 'downloading') {
        // no switch for weights that are not here: a download / cancel button instead
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'mm-dl';
        const downloading = st.cls === 'downloading';
        btn.textContent = downloading ? '取消' : (m.downloadable || (m.download && m.download.state === 'failed') ? (st.label === '下载失败' ? '重试' : '下载') : '不可下载');
        btn.disabled = !downloading && !m.downloadable;
        btn.title = downloading ? '取消下载（已下载的部分会保留，下次接着下）'
          : m.downloadable ? `从模型下载服务下载（${fmtMB((m.download_bytes || 0) / 1048576)}），下载后在本机离线运行`
          : '模型下载服务不可用：这台 Mac 需要能访问公司内网的 GB10';
        btn.addEventListener('click', (e) => { e.stopPropagation(); downloading ? this.cancelDownload(m.id) : this.download(m.id); });
        row.querySelector('.mm-switch').replaceWith(btn);
        if (downloading) {
          const bar = document.createElement('span');
          bar.className = 'mm-progress';
          bar.style.setProperty('--p', String((st.pct || 0) / 100));
          row.querySelector('.mm-text').appendChild(bar);
        }
      }
      const sw = row.querySelector('input') || document.createElement('input');
      sw.checked = m.loaded || st.label === '加载中…';
      sw.disabled = st.cls === 'loading' || st.cls === 'missing' || (inUse && m.loaded);
      sw.setAttribute('aria-label', `${m.loaded ? '卸载' : '加载'} ${prettyModelName(m)}`);
      const swLabel = row.querySelector('.mm-switch');
      if (swLabel) {
        swLabel.title = st.cls === 'missing' ? '这台 Mac 上还没有这个模型的权重' : inUse ? '当前对话正在使用，结束对话后才能卸载' : m.loaded ? '卸载（释放显存）' : '加载到显存';
        swLabel.addEventListener('click', (e) => e.stopPropagation());
      }
      sw.addEventListener('change', () => (sw.checked ? this.load(m.id) : this.unload(m.id)));
      row.addEventListener('click', () => this.select(m.id));
      row.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); this.select(m.id); }
        if (e.key === ' ') { e.preventDefault(); if (!sw.disabled) { sw.checked = !sw.checked; sw.dispatchEvent(new Event('change')); } }
      });
      list.appendChild(row);
    }
    const foot = document.createElement('p');
    foot.className = 'mm-foot';
    foot.textContent = '选择模型时会按需自动加载；关掉开关即可释放它占用的显存。';
    const focusedId = document.activeElement && document.activeElement.closest && this.menu.contains(document.activeElement)
      ? (document.activeElement.closest('.mm-row') || {}).dataset?.id : null;
    this.menu.replaceChildren(head, presetsWrap, list, foot);
    if (focusedId) {
      const again = this.menu.querySelector(`.mm-row[data-id="${focusedId}"]`);
      if (again) again.focus({ preventScroll: true });
    }
  }

  async _post(id, action, body) {
    const r = await fetch(`/v1/models/${encodeURIComponent(id)}/${action}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error((j.error && j.error.message) || `HTTP ${r.status}`), { code: j.error && j.error.code });
    return j;
  }

  async download(id) {
    try {
      this.set(await this._post(id, 'download'));
      this.toast('开始下载，完成后就能加载使用。');
    } catch (err) {
      this.toast(err.code === 'download_unavailable' ? '这台 Mac 没有配置模型下载服务。' : `无法下载 ${id}：${err.message}`);
    }
    this.refresh();
  }

  async cancelDownload(id) {
    try { this.set(await this._post(id, 'download/cancel')); } catch (_) { /* ignore */ }
  }

  async load(id) {
    if (this.busy.has(id)) return false;
    this.busy.set(id, 'loading');
    this.render();
    try {
      this.set(await this._post(id, 'load'));
      return true;
    } catch (err) {
      this.toast(`无法加载 ${id}：${err.message}`);
      return false;
    } finally {
      this.busy.delete(id);
      this.render();
    }
  }

  async unload(id) {
    if (this.busy.has(id)) return;
    if (this.isLive() && id === this.activeId()) {
      this.toast('这个模型正在对话中使用，请先结束对话。');
      this.render();
      return;
    }
    this.busy.set(id, 'unloading');
    this.render();
    try {
      this.set(await this._post(id, 'unload'));
    } catch (err) {
      this.toast(err.code === 'model_in_use' ? '另一个对话正在使用这个模型。' : `无法卸载 ${id}：${err.message}`);
    } finally {
      this.busy.delete(id);
      this.refresh();
    }
  }

  async select(id) {
    const m = this.models.find((x) => x.id === id);
    if (!m || this.busy.has(id)) return;
    if (m.available === false) {
      if (m.downloadable && !(m.download && m.download.state === 'downloading')) this.download(id);
      else this.toast(`${prettyModelName(m)} 的权重还不在这台 Mac 上。`);
      return;
    }
    if (!m.loaded && !(await this.load(id))) return;
    this.close();
    this.button.focus();
    this.onSelect(id);
  }
}
