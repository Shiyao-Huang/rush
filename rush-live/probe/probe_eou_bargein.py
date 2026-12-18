#!/usr/bin/env python3
"""Calibrate Rush-0.3B turn signals for the realtime policy (read-only).

(a) Semantic EOU: truncate speech at 50/75/100% then add 0..5 trailing noise ticks; re-encode
    the whole clip (training-style), teacher-force <|listen|> after every <aud>, read P(speak)
    at the LAST <aud>. Semantic => complete >> truncated at equal trailing silence.
(b) Echo vs barge-in vs backchannel: mic = -10 dB delayed TTS echo (+ user speech from 1.6 s),
    tts_ref = the TTS. Per-tick ctrl (teacher-forced listen) + FastReflex.
(c) P1+DAPO answer quality on the same clips (contiguous QA format).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

QX = Path(os.environ.get("RUSH_ROOT", Path(__file__).resolve().parents[2]))
for p in ("native-duplex-pretrain/models", "native-duplex-pretrain/data", "local_weights/audio_pkg"):
    sys.path.insert(0, str(QX / p))
from serve_dualffn_duplex import DualFFNRuntime, CONTROL_NAMES  # noqa: E402
from dualffn_duplex_pretrain import pad_to_ticks  # noqa: E402

QA_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并直接用自然简洁的语言回答用户问题。\n"
AUDIO = Path(__file__).parent / "audio"
T = 2560
rng = np.random.default_rng(1)


def load(n):
    return sf.read(str(AUDIO / n), dtype="float32")[0]


def nf(n, db=-60.0):
    return rng.standard_normal(n).astype(np.float32) * (10 ** (db / 20))


@torch.no_grad()
def ctrl_track(rt, mic, tts=None):
    mic_p, k = pad_to_ticks(mic, min_ticks=2, max_ticks=60)
    m = torch.from_numpy(mic_p).unsqueeze(0).to(rt.device)
    tt = None
    if tts is not None:
        tts = np.pad(tts, (0, max(0, len(mic_p) - len(tts))))[: len(mic_p)].astype(np.float32)
        tt = torch.from_numpy(tts).unsqueeze(0).to(rt.device)
    ae, rf = rt.model.encode_dual_stream(m, tt, n_ticks_list=[k], return_reflex_logits=True)
    d = rt.duplex_ids
    pref = rt.tokenizer.encode(QA_PREFIX, add_special_tokens=False)
    ids, am, pos = list(pref), [False] * len(pref), []
    for _ in range(k):
        pos.append(len(ids)); ids.append(d["<|aud|>"]); am.append(True)
        ids.append(d["<|listen|>"]); am.append(False)
    mask = torch.tensor([am], dtype=torch.bool, device=rt.device)
    tok = rt.model.get_input_embeddings()(torch.tensor([ids], device=rt.device)).clone()
    tok[0, mask[0].nonzero().squeeze(-1)[:k]] = ae[0, :k].to(tok.dtype)
    rt.model.router_ctx.audio_mask = mask
    try:
        h = rt.model.get_base_lm()(inputs_embeds=tok, use_cache=False).last_hidden_state[0]
    finally:
        rt.model.router_ctx.audio_mask = None
    W = rt.model.get_lm_head().weight[[d[c] for c in CONTROL_NAMES]]
    P = torch.softmax((h[pos] @ W.T).float(), -1).cpu().numpy()
    R = torch.sigmoid(rf[0, :k].float()).cpu().numpy()
    return P, R


def semantic_eou(rt, clips):
    out = {}
    for c in clips:
        w = load(c)
        row = {}
        for frac in (0.5, 0.75, 1.0):
            cut = w[: int(len(w) * frac)]
            vals = []
            for tail in (0, 1, 2, 3, 5):
                sig = np.concatenate([np.zeros(int(0.3 * 16000), np.float32), cut, np.zeros(tail * T, np.float32)])
                sig = sig + nf(len(sig))
                P, R = ctrl_track(rt, sig)
                vals.append((round(float(P[-1][5]), 2), round(float(R[-1][0]), 2)))
            row[f"{int(frac * 100)}%"] = vals
        out[c] = row
        print(f"  {c:18s} " + "  ".join(f"{k}: " + " ".join(f"{s:.2f}/{e:.2f}" for s, e in v) for k, v in row.items()))
    return out


def echo_scenarios(rt):
    tts = load("zh_long_answer.wav")
    dly = int(0.06 * 16000)
    echo = np.concatenate([np.zeros(dly, np.float32), tts])[: len(tts)] * (10 ** (-10 / 20))
    res = {}
    cases = {"echo_only": None, "bc_嗯": "bc_en.wav", "bc_对对": "bc_dui.wav",
             "int_等一下": "int_stop.wav", "int_wait": "int_wait.wav", "user_q_paris": "en_paris.wav"}
    for name, user in cases.items():
        mic = echo.copy()
        onset = int(1.6 * 16000)
        if user:
            u = load(user)
            mic[onset:onset + len(u)] += u[: max(0, len(mic) - onset)]
        mic = mic + nf(len(mic))
        P, R = ctrl_track(rt, mic, tts)
        on_t = onset // T
        seq = []
        for t in range(len(P)):
            top = CONTROL_NAMES[int(P[t].argmax())].strip("<|>")
            seq.append(f"{t}:{top[:2]}{'*' if t == on_t else ''}(b{P[t][2]:.2f},r{R[t][1]:.2f})")
        res[name] = {"onset_tick": on_t, "ticks": seq}
        print(f"  {name:12s} onset_tick={on_t if user else '-'} :: " + " ".join(seq[max(0, on_t - 2): on_t + 8]))
    return res


@torch.no_grad()
def answers(rt, clips):
    from probe_torch_reference import offline  # same dir
    out = {}
    for c in clips:
        r = offline(rt, load(c))
        out[c] = r["qa_contig"]
        print(f"  {c:18s} {r['qa_contig'][:110]!r}")
    return out


def main():
    llm, pkg = str(QX / "local_weights/MNN-Pocket-0.3B"), str(QX / "local_weights/audio_pkg")
    clips = ["zh_beijing.wav", "en_paris.wav", "zh_movie.wav", "zh_intro.wav", "en_ocean.wav"]
    report = {}
    for ck in ("dualffn_03b_stage_p1_dapo_ckpt.pt", "dualffn_03b_stage_p2_bilingual_ckpt.pt"):
        rt = DualFFNRuntime(llm, str(QX / "local_weights" / ck), audio_pkg_dir=pkg)
        print(f"\n######## {ck}\n(a) P(speak)/reflex_eou at last tick for tails 0,1,2,3,5 ticks")
        a = semantic_eou(rt, clips)
        print("(b) echo/barge-in: tick:ctrl(barge_p, reflex_barge)   * = user onset")
        b = echo_scenarios(rt)
        print("(c) answers (qa contiguous)")
        c = answers(rt, ["zh_beijing.wav", "en_paris.wav", "zh_math.wav", "zh_movie.wav"])
        report[ck] = {"semantic_eou": a, "echo": b, "answers": c}
        del rt
        torch.mps.empty_cache()
    Path(Path(__file__).parent / "probe_eou_bargein.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
