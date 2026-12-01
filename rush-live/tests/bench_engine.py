#!/usr/bin/env python3
"""Warm latency of the realtime primitives on this machine (writes probe/bench_engine_<quant>.json)."""
from __future__ import annotations

import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rushlive.engine import DecodeConfig, RushEngine, Stop, Token  # noqa: E402
from rushlive.paths import SAMPLES_DIR, TICK_SAMPLES  # noqa: E402


def p50(xs):
    return round(statistics.median(xs), 2)


def main():
    quant = sys.argv[1] if len(sys.argv) > 1 else "w8"
    mx.reset_peak_memory()
    eng = RushEngine(quant=quant)
    eng.warmup()
    rng = np.random.default_rng(0)
    res = {"quant": quant, "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
           "mlx": mx.__version__, "os": platform.platform(), "weights_mb": eng.meta["weights_mb"], "load_s": eng.meta["load_s"],
           "features_ms": {}, "turn_score_ms": {}}
    for k in (5, 10, 20, 40, 75):
        wav = (rng.standard_normal(k * TICK_SAMPLES) * 0.05).astype(np.float32)
        f, t = [], []
        for _ in range(8):
            t0 = time.perf_counter(); h = eng.features(wav, None, k); f.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter(); eng.turn_score(h, k); t.append((time.perf_counter() - t0) * 1000)
        res["features_ms"][k] = p50(f[2:])
        res["turn_score_ms"][k] = p50(t[2:])
    w = sf.read(str(SAMPLES_DIR / "en_ocean.wav"), dtype="float32")[0]
    k = int(np.ceil(len(w) / TICK_SAMPLES)); w = np.pad(w, (0, k * TICK_SAMPLES - len(w)))
    h = eng.features(w, None, k)
    runs = []
    for _ in range(3):
        t0 = time.perf_counter(); first = None; n = 0
        for ev in eng.answer(h, k, cfg=DecodeConfig(max_new_tokens=96, repetition_penalty=1.0, no_repeat_ngram=0)):
            if isinstance(ev, Token) and first is None:
                first = (time.perf_counter() - t0) * 1000
            if isinstance(ev, Stop):
                n = ev.n_tokens; dec = ev.decode_ms
        runs.append({"first_token_ms": round(first, 1), "tokens": n, "tps": round(n / (dec / 1000), 1)})
    res["answer_en_ocean"] = runs[-1]
    t0 = time.perf_counter(); n = 0
    for ev in eng.text_answer("用三句话介绍一下长城。", cfg=DecodeConfig(max_new_tokens=96)):
        if isinstance(ev, Stop):
            n = ev.n_tokens; dec = ev.decode_ms
    res["text_answer"] = {"tokens": n, "tps": round(n / (dec / 1000), 1)}
    res["peak_mem_mb"] = round(mx.get_peak_memory() / 2 ** 20, 1)
    res["active_mem_mb"] = round(mx.get_active_memory() / 2 ** 20, 1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / "probe" / f"bench_engine_{quant}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
