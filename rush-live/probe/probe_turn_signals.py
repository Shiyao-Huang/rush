#!/usr/bin/env python3
"""Probe which turn-taking signals in the Rush 0.3B family are usable on real audio (read-only).

A) Pocket ckpts (P2 bilingual, P1+DAPO): offline teacher-forced interleaved control distribution
   per tick, using whole-clip encoding exactly as in training, with a -60 dBFS noise floor.
B) Rush-Jev-0.3B: turn_state / response_policy / speech_presence / barge_in_type on
   complete utterance, mid-utterance truncation, speech + trailing silence, noise only.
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
for p in ("native-duplex-pretrain/models", "native-duplex-pretrain/data", "native-duplex-pretrain/jev_decision", "local_weights/audio_pkg"):
    sys.path.insert(0, str(QX / p))

from serve_dualffn_duplex import DualFFNRuntime, CONTROL_NAMES  # noqa: E402
from dualffn_duplex_pretrain import pad_to_ticks  # noqa: E402
from jev_core import format_decision_prompt, load_decision_schema, resolve_option_token_ids  # noqa: E402

QA_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并直接用自然简洁的语言回答用户问题。\n"
AUDIO = Path(__file__).parent / "audio"
RNG = np.random.default_rng(0)


def load(name):
    w, _ = sf.read(str(AUDIO / name), dtype="float32")
    return w


def floor(n, db=-60.0):
    return (RNG.standard_normal(n).astype(np.float32) * (10 ** (db / 20)))


def with_pad(w, lead=0.5, tail=0.0):
    sig = np.concatenate([np.zeros(int(lead * 16000), np.float32), w, np.zeros(int(tail * 16000), np.float32)])
    return sig + floor(len(sig))


@torch.no_grad()
def ctrl_profile(rt, wav):
    """Teacher-forced (<aud> <|listen|>)* context; record ctrl softmax at every <aud> position."""
    wav_p, k = pad_to_ticks(wav, min_ticks=2, max_ticks=60)
    mic = torch.from_numpy(wav_p).unsqueeze(0).to(rt.device)
    ae, rf = rt.model.encode_dual_stream(mic, None, n_ticks_list=[k], return_reflex_logits=True)
    d = rt.duplex_ids
    pref = rt.tokenizer.encode(QA_PREFIX, add_special_tokens=False)
    ids, am = list(pref), [False] * len(pref)
    aud_pos = []
    for t in range(k):
        aud_pos.append(len(ids)); ids.append(d["<|aud|>"]); am.append(True)
        ids.append(d["<|listen|>"]); am.append(False)
    in_ids = torch.tensor([ids], device=rt.device)
    mask = torch.tensor([am], dtype=torch.bool, device=rt.device)
    tok = rt.model.get_input_embeddings()(in_ids).clone()
    slots = mask[0].nonzero().squeeze(-1)
    tok[0, slots[:k]] = ae[0, :k].to(tok.dtype)
    rt.model.router_ctx.audio_mask = mask
    try:
        h = rt.model.get_base_lm()(inputs_embeds=tok, use_cache=False).last_hidden_state[0]
    finally:
        rt.model.router_ctx.audio_mask = None
    W = rt.model.get_lm_head().weight[[d[c] for c in CONTROL_NAMES]]
    P = torch.softmax((h[aud_pos] @ W.T).float(), -1).cpu().numpy()
    R = torch.sigmoid(rf[0, :k].float()).cpu().numpy()
    return P, R, k


@torch.no_grad()
def jev_decide(rt, schema, opt_ids, cal, wav, dims):
    wav_p, k = pad_to_ticks(wav, min_ticks=2, max_ticks=60)
    mic = torch.from_numpy(wav_p).unsqueeze(0).to(rt.device)
    ae = rt.model.encode_dual_stream(mic, None, n_ticks_list=[k])
    sys_ids = rt.tokenizer.encode(schema["system_prefix"], add_special_tokens=False)
    out = {}
    for dim in dims:
        q = rt.tokenizer.encode(format_decision_prompt(schema["dimensions"][dim]), add_special_tokens=False)
        ids = sys_ids + [rt.duplex_ids["<|aud|>"]] * k + q
        am = [False] * len(sys_ids) + [True] * k + [False] * len(q)
        in_ids = torch.tensor([ids], device=rt.device)
        mask = torch.tensor([am], dtype=torch.bool, device=rt.device)
        tok = rt.model.get_input_embeddings()(in_ids).clone()
        tok[0, len(sys_ids):len(sys_ids) + k] = ae[0, :k].to(tok.dtype)
        rt.model.router_ctx.audio_mask = mask
        try:
            h = rt.model.get_base_lm()(inputs_embeds=tok, use_cache=False).last_hidden_state[0, -1]
        finally:
            rt.model.router_ctx.audio_mask = None
        lg = (rt.model.get_lm_head().weight[opt_ids] @ h).float()
        t = cal.get(dim, 1.0)
        p = torch.softmax(lg / t, -1).cpu().numpy()
        out[dim] = "ABCD"[int(p.argmax())] + " " + " ".join(f"{x:.2f}" for x in p)
    return out


def main():
    llm = str(QX / "local_weights/MNN-Pocket-0.3B")
    pkg = str(QX / "local_weights/audio_pkg")
    report = {}
    clips = ["zh_beijing.wav", "en_paris.wav", "zh_movie.wav"]
    for ck in ("dualffn_03b_stage_p2_bilingual_ckpt.pt", "dualffn_03b_stage_p1_dapo_ckpt.pt"):
        rt = DualFFNRuntime(llm, str(QX / "local_weights" / ck), audio_pkg_dir=pkg)
        report[ck] = {}
        for c in clips:
            w = with_pad(load(c), lead=0.5, tail=0.8)
            P, R, k = ctrl_profile(rt, w)
            speech_end_tick = int((0.5 * 16000 + len(load(c))) / 2560)
            print(f"\n== {ck[:24]} {c} ticks={k} speech_end≈tick {speech_end_tick}")
            rows = []
            for t in range(k):
                top = CONTROL_NAMES[int(P[t].argmax())].strip("<|>")
                rows.append({"t": t, "top": top, "listen": round(float(P[t][0]), 2), "speak": round(float(P[t][5]), 2),
                             "barge": round(float(P[t][2]), 2), "eou": round(float(R[t][0]), 2), "echo_sil": round(float(R[t][3]), 2)})
                print(f"  t{t:02d} {top:11s} listen={P[t][0]:.2f} speak={P[t][5]:.2f} barge={P[t][2]:.2f} | eou={R[t][0]:.2f} echo_sil={R[t][3]:.2f}")
            report[ck][c] = rows
        del rt
        torch.mps.empty_cache()

    # B) Jev decisions
    jck = torch.load(str(QX / "local_weights/best_dualffn_jev_03b_ckpt.pt"), map_location="cpu")
    cal = {}
    if isinstance(jck.get("calibrator"), dict) and "log_temp" in jck["calibrator"]:
        names = list(load_decision_schema()["dimensions"].keys())
        lt = jck["calibrator"]["log_temp"].float().clamp(-1.5, 2.0).exp().tolist()
        cal = dict(zip(names, lt))
    rt = DualFFNRuntime(llm, str(QX / "local_weights/best_dualffn_jev_03b_ckpt.pt"), audio_pkg_dir=pkg)
    schema = load_decision_schema()
    opt_ids = resolve_option_token_ids(rt.tokenizer)
    dims = ["turn_state", "response_policy", "speech_presence", "barge_in_type"]
    print("\n== Rush-Jev-0.3B  (turn_state A=done B=mid-pause C=speaking D=silence; response_policy A=reply B=wait C=backchannel D=silent)")
    report["jev"] = {}
    for c in clips + ["zh_intro.wav"]:
        w = load(c)
        cases = {
            "complete+0.3s": with_pad(w, 0.3, 0.3),
            "first_55%": with_pad(w[: int(len(w) * 0.55)], 0.3, 0.0),
            "complete+1.2s": with_pad(w, 0.3, 1.2),
        }
        for name, sig in cases.items():
            r = jev_decide(rt, schema, opt_ids, cal, sig, dims)
            report["jev"][f"{c}|{name}"] = r
            print(f"  {c:14s} {name:14s} " + " | ".join(f"{k}={v}" for k, v in r.items()))
    r = jev_decide(rt, schema, opt_ids, cal, floor(int(2.0 * 16000)), dims)
    report["jev"]["noise_only_2s"] = r
    print(f"  {'noise-only':14s} {'2.0s':14s} " + " | ".join(f"{k}={v}" for k, v in r.items()))
    Path(Path(__file__).parent / "probe_turn_signals.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
