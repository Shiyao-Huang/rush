#!/usr/bin/env python3
"""Parity: MLX Rush-0.8B (Qwen3.5 + DualFFN) vs the official transformers reference (tests/ref08b.py, CPU fp32).

Same inputs on both sides: the h_cat features in .cache/feats (MLX encoder in fp32, itself exact vs PyTorch).
Usage: python3 tests/test_lm08b_parity.py [fp16|bf16|w8|w4]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rushlive.engine import DecodeConfig, RushEngine, Stop, Token  # noqa: E402

REF = ROOT / ".cache/ref08b/dualffn_08b_stage_p1_dapo_ckpt.json"


def main() -> int:
    quant = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    ref = json.loads(REF.read_text())
    eng = RushEngine(model="rush-0.8b", quant="fp16" if quant == "bf16" else quant)
    if quant == "bf16":
        eng.lm.set_dtype(mx.bfloat16)
        for a in eng.adapters.values():
            a.set_dtype(mx.bfloat16)
        eng.prefix = {k: eng._prefill_text(eng.tok.encode(t)) for k, t in (("asr", eng_prefix("asr")), ("qa", eng_prefix("qa")))}
    print(f"MLX rush-0.8b {quant}: load {eng.load_s:.1f}s, weights {eng.meta['weights_mb']} MB")
    ok = True
    ids = ref["text"]["ids"]
    assert ids == eng.tok.encode("请用一句话解释什么是全双工语音交互。"), "tokenizer mismatch"
    c = eng.lm.new_cache()
    lg = np.array(eng.lm.logits(eng.lm.forward(eng.lm.embed(ids, None), c))[0].astype(mx.float32))
    top1 = float(np.mean(lg.argmax(-1) == np.array(ref["text"]["logits_top5"])[:, 0]))
    d = np.abs(lg[:, :2048] - np.array(ref["text"]["logits_slice"])).max()
    print(f"[text] tokens={len(ids)} top1_agree={top1:.2f} max|dlogit| (first 2048 ids)={d:.3f}  "
          f"ref zero-forgetting diff={ref['text']['zero_forgetting_max_diff']}")
    ok &= top1 >= (0.85 if quant == "w4" else 0.95)
    feats = ROOT / ".cache/feats"
    index = json.loads((feats / "index.json").read_text())
    flips_total = 0
    for key, pref in ref["ctrl"].items():
        name, pname = key.split("|")
        h = mx.array(np.load(feats / f"{name}.npy")).astype(mx.float16)
        k = index[name]["k"]
        eng.turn_prefix_kind = pname
        p = np.array([eng.turn_score(h, t + 1).p_speak for t in range(k)])
        r = np.array(pref)
        flips = int(np.sum((p > 0.5) != (r > 0.5)))
        flips_total += flips
        print(f"[turn] {key:22s} max|dP|={np.abs(p - r).max():.3f} flips={flips}")
        print("        ref " + " ".join(f"{v:.2f}" for v in r))
        print("        mlx " + " ".join(f"{v:.2f}" for v in p))
    ok &= flips_total <= (2 if quant in ("fp16", "bf16", "w8") else 6)
    for key, want in ref["answers"].items():
        name, pname = key.split("|")
        h = mx.array(np.load(feats / f"{name}.npy")).astype(mx.float16)
        toks, text = [], ""
        for ev in eng.answer(h, index[name]["k"], cfg=DecodeConfig(max_new_tokens=40, repetition_penalty=1.0, no_repeat_ngram=0),
                             prefix=pname):
            if isinstance(ev, Token):
                toks.append(ev.id)
            elif isinstance(ev, Stop):
                text = ev.text
        wt = want["tokens"]
        n = min(len(wt), 40)
        common = next((i for i in range(min(len(toks), n)) if toks[i] != wt[i]), min(len(toks), n))
        print(f"[answer] {key:16s} common={common}/{n} ref={want['text'][:50]!r} mlx={text[:50]!r}")
        if quant in ("fp16", "bf16"):
            ok &= common >= min(8, n)
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def eng_prefix(kind):
    from rushlive.paths import ASR_PREFIX, QA_PREFIX
    return ASR_PREFIX if kind == "asr" else QA_PREFIX


if __name__ == "__main__":
    raise SystemExit(main())
