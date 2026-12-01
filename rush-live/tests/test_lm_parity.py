#!/usr/bin/env python3
"""Parity: MLX RushEngine vs the PyTorch reference (DualFFNRuntime forced to CPU fp32).

1. Pure text: base logits (MLX has no adapter on this path).
2. Turn adapter (P1+DAPO): per-tick P(speak) at the last <aud> of the training-format context.
3. Answer adapter (P2): greedy reply tokens, contiguous format, no repetition control.
Usage: python3 tests/test_lm_parity.py [fp16|w8|w4]
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rushlive.engine import DecodeConfig, RushEngine, Stop, Token  # noqa: E402
from rushlive.paths import ADAPTERS, ASR_PREFIX, AUDIO_PKG, BASE_DIR, QA_PREFIX, QX, SAMPLES_DIR  # noqa: E402

for p in ("native-duplex-pretrain/models", "native-duplex-pretrain/data"):
    sys.path.insert(0, str(QX / p))
sys.path.insert(0, str(AUDIO_PKG))
torch.backends.mps.is_available = lambda: False  # force the reference onto CPU fp32
from serve_dualffn_duplex import CONTROL_NAMES, DualFFNRuntime  # noqa: E402
from dualffn_duplex_pretrain import pad_to_ticks  # noqa: E402

RNG = np.random.default_rng(7)


def clip(name, lead=0.5, tail=0.8):
    w = sf.read(str(SAMPLES_DIR / name), dtype="float32")[0]
    s = np.concatenate([np.zeros(int(lead * 16000), np.float32), w, np.zeros(int(tail * 16000), np.float32)])
    return s + RNG.standard_normal(len(s)).astype(np.float32) * 1e-3


@torch.no_grad()
def ref_ctrl(rt, wav, prefix):
    wp, k = pad_to_ticks(wav, 2, 60)
    ae = rt.model.encode_dual_stream(torch.from_numpy(wp)[None], None, n_ticks_list=[k])
    d = rt.duplex_ids
    pref = rt.tokenizer.encode(prefix, add_special_tokens=False)
    ids, am, pos = list(pref), [False] * len(pref), []
    for _ in range(k):
        pos.append(len(ids)); ids.append(d["<|aud|>"]); am.append(True)
        ids.append(d["<|listen|>"]); am.append(False)
    mask = torch.tensor([am])
    tok = rt.model.get_input_embeddings()(torch.tensor([ids])).clone()
    tok[0, mask[0].nonzero().squeeze(-1)[:k]] = ae[0, :k].to(tok.dtype)
    rt.model.router_ctx.audio_mask = mask
    try:
        h = rt.model.get_base_lm()(inputs_embeds=tok, use_cache=False).last_hidden_state[0]
    finally:
        rt.model.router_ctx.audio_mask = None
    W = rt.model.get_lm_head().weight[[d[c] for c in CONTROL_NAMES]]
    return torch.softmax(h[pos] @ W.T, -1)[:, 5].numpy(), wp, k


@torch.no_grad()
def ref_answer(rt, wav, max_new=40):
    wp, k = pad_to_ticks(wav, 2, 60)
    ae = rt.model.encode_dual_stream(torch.from_numpy(wp)[None], None, n_ticks_list=[k])
    d = rt.duplex_ids
    pref = rt.tokenizer.encode(QA_PREFIX, add_special_tokens=False)
    ids = pref + [d["<|aud|>"]] * k + [d["<|speak|>"]]
    am = torch.tensor([[False] * len(pref) + [True] * k + [False]])
    tok = rt.model.get_input_embeddings()(torch.tensor([ids])).clone()
    tok[0, len(pref):len(pref) + k] = ae[0, :k]
    base, head, emb = rt.model.get_base_lm(), rt.model.get_lm_head(), rt.model.get_input_embeddings()
    past, step_in, out = None, tok, []
    for i in range(max_new):
        rt.model.router_ctx.audio_mask = am if i == 0 else None
        try:
            o = base(inputs_embeds=step_in, past_key_values=past, use_cache=True)
        finally:
            rt.model.router_ctx.audio_mask = None
        past = o.past_key_values
        lg = head(o.last_hidden_state[:, -1])[0]
        lg[65536:] = -float("inf"); lg[d["<|eot|>"]] = head(o.last_hidden_state[:, -1])[0][d["<|eot|>"]]
        nt = int(lg.argmax())
        if nt in (d["<|eot|>"], 65512, 65510):
            break
        out.append(nt)
        step_in = emb(torch.tensor([[nt]]))
    return out, wp, k


def main() -> int:
    quant = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    eng = RushEngine(quant=quant, turn_prefix="qa")
    print(f"MLX engine quant={quant} load={eng.load_s:.1f}s weights={eng.meta['weights_mb']} MB")
    ok = True

    # 1. pure text
    ref_turn = DualFFNRuntime(str(BASE_DIR), str(ADAPTERS["turn"]), audio_pkg_dir=str(AUDIO_PKG))
    ids = eng.tok.encode("请用一句话解释什么是全双工语音交互。")
    ids_ref = ref_turn.tokenizer.encode("请用一句话解释什么是全双工语音交互。", add_special_tokens=False)
    assert ids == ids_ref, (ids, ids_ref)
    with torch.no_grad():
        ref_lg = ref_turn.model.get_lm_head()(ref_turn.model.get_base_lm()(input_ids=torch.tensor([ids])).last_hidden_state)[0, :, :65536].numpy()
    c = eng.lm.new_cache()
    mlx_lg = np.array(eng.lm.logits(eng.lm.forward(eng.lm.embed(ids, None), c))[0].astype(mx.float32))
    top_agree = float(np.mean(ref_lg.argmax(-1) == mlx_lg.argmax(-1)))
    print(f"[text] tokens={len(ids)} max|dlogit|={np.abs(ref_lg - mlx_lg).max():.3f} top1_agree={top_agree:.2f}")
    ok &= top_agree >= (0.9 if quant != "w4" else 0.7)

    # 2. turn adapter per-tick P(speak)
    for name in ("zh_beijing.wav", "en_paris.wav", "zh_movie.wav"):
        p_ref, wp, k = ref_ctrl(ref_turn, clip(name), QA_PREFIX)
        h = eng.features(wp, None, k)
        p_mlx = np.array([eng.turn_score(h, t + 1).p_speak for t in range(k)])
        err = np.abs(p_ref - p_mlx)
        flips = int(np.sum((p_ref > 0.5) != (p_mlx > 0.5)))
        print(f"[turn] {name:16s} k={k} max|dP|={err.max():.3f} mean={err.mean():.3f} decision_flips={flips}")
        print("        ref " + " ".join(f"{v:.2f}" for v in p_ref))
        print("        mlx " + " ".join(f"{v:.2f}" for v in p_mlx))
        ok &= flips <= (1 if quant == "fp16" else 3)
    del ref_turn

    # 3. answer adapter greedy tokens
    ref_ans = DualFFNRuntime(str(BASE_DIR), str(ADAPTERS["answer"]), audio_pkg_dir=str(AUDIO_PKG))
    for name in ("zh_beijing.wav", "en_paris.wav", "zh_movie.wav"):
        w = sf.read(str(SAMPLES_DIR / name), dtype="float32")[0]
        toks_ref, wp, k = ref_answer(ref_ans, w)
        h = eng.features(wp, None, k)
        toks = []
        for ev in eng.answer(h, k, cfg=DecodeConfig(max_new_tokens=40, repetition_penalty=1.0, no_repeat_ngram=0)):
            if isinstance(ev, Token):
                toks.append(ev.id)
            elif isinstance(ev, Stop):
                toks_all = ev
        n = min(len(toks_ref), 40)
        agree = next((i for i in range(min(len(toks), n)) if toks[i] != toks_ref[i]), min(len(toks), n))
        print(f"[answer] {name:16s} ref={eng.tok.decode(toks_ref)[:60]!r}")
        print(f"         {'':16s} mlx={toks_all.text[:60]!r} common_prefix={agree}/{n}")
        ok &= agree >= min(8, n) or quant != "fp16"
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
