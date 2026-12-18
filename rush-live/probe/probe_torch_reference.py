#!/usr/bin/env python3
"""Probe the PyTorch reference DualFFN-Pocket-0.3B on real speech (read-only).

Checks, per utterance:
  qa_contig : qa_prefix + <aud>*k + <|speak|>                      -> answer
  qa_inter  : qa_prefix + (<aud> <|listen|>)*(k-1) + <aud> <|speak|> -> answer
  asr       : asr_prefix + <aud>*k + <|speak|>                      -> transcript
Then a streaming probe: per-tick control distribution + FastReflex probs over
silence + speech + silence, with the interleaved <aud> CTRL format used in training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

QX = Path(os.environ.get("RUSH_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(QX / "native-duplex-pretrain" / "models"))
sys.path.insert(0, str(QX / "native-duplex-pretrain" / "data"))
sys.path.insert(0, str(QX / "local_weights" / "audio_pkg"))

from serve_dualffn_duplex import DualFFNRuntime, CONTROL_NAMES  # noqa: E402
from dualffn_duplex_pretrain import TICK_SAMPLES, pad_to_ticks  # noqa: E402

ASR_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并实时响应。\n"
QA_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并直接用自然简洁的语言回答用户问题。\n"


def load16k(p: Path) -> np.ndarray:
    w, sr = sf.read(str(p), dtype="float32")
    assert sr == 16000
    return w if w.ndim == 1 else w.mean(axis=1)


@torch.no_grad()
def greedy_from_embeds(rt: DualFFNRuntime, tok_emb, aud_mask, max_new=80):
    m = rt.model
    base, head, emb = m.get_base_lm(), m.get_lm_head(), m.get_input_embeddings()
    stop = rt.stop_ids
    duplex = set(rt.duplex_ids.values())
    past = None
    step_in = tok_emb
    out = []
    for i in range(max_new):
        m.router_ctx.audio_mask = aud_mask if i == 0 else None
        try:
            o = base(inputs_embeds=step_in, past_key_values=past, use_cache=True)
        finally:
            m.router_ctx.audio_mask = None
        past = o.past_key_values
        nt = int(head(o.last_hidden_state[:, -1, :]).argmax(-1).item())
        if nt in stop:
            break
        out.append(nt)
        step_in = emb(torch.tensor([[nt]], device=rt.device))
    txt = [t for t in out if t not in duplex]
    ctrl = [rt.id_to_duplex[t] for t in out if t in duplex]
    return rt.tokenizer.decode(txt, skip_special_tokens=True).strip(), ctrl


@torch.no_grad()
def build_embeds(rt, prefix_ids, aud_emb, k, interleaved):
    d = rt.duplex_ids
    ids, am = list(prefix_ids), [False] * len(prefix_ids)
    for t in range(k):
        ids.append(d["<|aud|>"]); am.append(True)
        if interleaved:
            ids.append(d["<|speak|>"] if t == k - 1 else d["<|listen|>"]); am.append(False)
    if not interleaved:
        ids.append(d["<|speak|>"]); am.append(False)
    in_ids = torch.tensor([ids], device=rt.device)
    aud_mask = torch.tensor([am], dtype=torch.bool, device=rt.device)
    tok = rt.model.get_input_embeddings()(in_ids).clone()
    slots = aud_mask[0].nonzero().squeeze(-1)
    tok[0, slots[:k]] = aud_emb[0, :k].to(tok.dtype)
    return tok, aud_mask


@torch.no_grad()
def offline(rt, wav):
    wav_p, k = pad_to_ticks(wav, min_ticks=2, max_ticks=60)
    mic = torch.from_numpy(wav_p).unsqueeze(0).to(rt.device)
    t0 = time.perf_counter()
    aud_emb, reflex = rt.model.encode_dual_stream(mic, None, n_ticks_list=[k], return_reflex_logits=True)
    enc_ms = (time.perf_counter() - t0) * 1000
    tok = rt.tokenizer
    qa_ids = tok.encode(QA_PREFIX, add_special_tokens=False)
    asr_ids = tok.encode(ASR_PREFIX, add_special_tokens=False)
    res = {"ticks": k, "emb_len": int(aud_emb.shape[1]), "enc_ms": round(enc_ms, 1)}
    for name, pref, inter in (("qa_contig", qa_ids, False), ("qa_inter", qa_ids, True), ("asr", asr_ids, False)):
        e, am = build_embeds(rt, pref, aud_emb, k, inter)
        t0 = time.perf_counter()
        txt, ctrl = greedy_from_embeds(rt, e, am)
        res[name] = txt
        res[name + "_ctrl"] = ctrl
        res[name + "_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    r = torch.sigmoid(reflex[0].float())
    res["reflex_last"] = [round(float(x), 3) for x in r[min(k, r.shape[0]) - 1]]
    return res


@torch.no_grad()
def streaming(rt, wav, lead_s=0.8, tail_s=1.6, window_ticks=16):
    """Interleaved per-tick: <aud> -> ctrl dist (6 rows) -> append argmax ctrl (teacher=self)."""
    m = rt.model
    d = rt.duplex_ids
    base, head, emb = m.get_base_lm(), m.get_lm_head(), m.get_input_embeddings()
    sig = np.concatenate([np.zeros(int(lead_s * 16000), np.float32), wav, np.zeros(int(tail_s * 16000), np.float32)])
    n = int(np.ceil(len(sig) / TICK_SAMPLES))
    sig = np.pad(sig, (0, n * TICK_SAMPLES - len(sig)))
    qa_ids = rt.tokenizer.encode(QA_PREFIX, add_special_tokens=False)
    o = base(inputs_embeds=emb(torch.tensor([qa_ids], device=rt.device)), use_cache=True)
    past = o.past_key_values
    ctrl_ids = torch.tensor([d[c] for c in CONTROL_NAMES], device=rt.device)
    rows = []
    for t in range(n):
        lo = max(0, (t + 1 - window_ticks) * TICK_SAMPLES)
        win = sig[lo:(t + 1) * TICK_SAMPLES]
        ticks = len(win) // TICK_SAMPLES
        mic = torch.from_numpy(win).unsqueeze(0).to(rt.device)
        ae, rf = m.encode_dual_stream(mic, None, n_ticks_list=[ticks], return_reflex_logits=True)
        idx = min(ticks, ae.shape[1]) - 1
        a1 = ae[:, idx:idx + 1].to(emb.weight.dtype)
        m.router_ctx.audio_mask = torch.tensor([[True]], device=rt.device)
        try:
            o = base(inputs_embeds=a1, past_key_values=past, use_cache=True)
        finally:
            m.router_ctx.audio_mask = None
        past = o.past_key_values
        h = o.last_hidden_state[:, -1]
        full = head(h).float()[0]
        top_full = int(full.argmax())
        cl = full[ctrl_ids]
        p = torch.softmax(cl, -1)
        a = int(p.argmax())
        ctrl = CONTROL_NAMES[a]
        o = base(inputs_embeds=emb(torch.tensor([[d[ctrl]]], device=rt.device)), past_key_values=past, use_cache=True)
        past = o.past_key_values
        r = torch.sigmoid(rf[0, idx].float())
        rms = float(np.sqrt(np.mean(sig[t * TICK_SAMPLES:(t + 1) * TICK_SAMPLES] ** 2)))
        rows.append({
            "t": round(t * 0.16, 2), "rms": round(rms, 3), "ctrl": ctrl,
            "p": {c.strip("<|>"): round(float(x), 2) for c, x in zip(CONTROL_NAMES, p)},
            "top_full_is_ctrl": top_full in set(d.values()),
            "reflex": {"eou": round(float(r[0]), 2), "barge": round(float(r[1]), 2), "estop": round(float(r[2]), 2), "echo_sil": round(float(r[3]), 2)},
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(QX / "local_weights/dualffn_03b_stage_p2_bilingual_ckpt.pt"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "probe_torch_reference.json"))
    ap.add_argument("--stream", nargs="*", default=["zh_beijing.wav", "en_paris.wav"])
    a = ap.parse_args()
    rt = DualFFNRuntime(str(QX / "local_weights/MNN-Pocket-0.3B"), a.ckpt, audio_pkg_dir=str(QX / "local_weights/audio_pkg"))
    audio_dir = Path(__file__).parent / "audio"
    report = {"ckpt": Path(a.ckpt).name, "offline": {}, "stream": {}}
    for p in sorted(audio_dir.glob("*.wav")):
        r = offline(rt, load16k(p))
        report["offline"][p.name] = r
        print(f"\n== {p.name}  ticks={r['ticks']} emb_len={r['emb_len']} enc={r['enc_ms']}ms reflex_last={r['reflex_last']}")
        for k in ("qa_contig", "qa_inter", "asr"):
            print(f"  {k:9s} [{r[k + '_ms']:6.0f} ms] {r[k]!r}  ctrl={r[k + '_ctrl']}")
    for name in a.stream:
        rows = streaming(rt, load16k(audio_dir / name))
        report["stream"][name] = rows
        print(f"\n== STREAM {name}")
        for row in rows:
            p = row["p"]
            print(f"  t={row['t']:5.2f} rms={row['rms']:.3f} {row['ctrl']:16s} listen={p['listen']:.2f} speak={p['speak']:.2f} "
                  f"barge={p['barge_in']:.2f} bc={p['backchannel']:.2f} estop={p['estop']:.2f} | reflex {row['reflex']} topctrl={row['top_full_is_ctrl']}")
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
