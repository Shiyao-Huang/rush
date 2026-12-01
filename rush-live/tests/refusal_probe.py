#!/usr/bin/env python3
"""Why do rush-0.8b / rush-0.3b-edge "refuse" ("I'm sorry, but I can't assist with that") on live speech?

Offline, MLX, greedy, the same features -> answer path a live session uses (1 preroll tick + speech + 2 silent ticks,
no playback reference). Each probe clip is played clean and under 5 acoustic conditions (noise 10 dB SNR, room
reverb, far-field = reverb + noise + -12 dB, quiet -20 dB, fast 1.1x).

  python3 tests/refusal_probe.py run --models rush-0.8b --out A.json          # one model alone in this process
  python3 tests/refusal_probe.py run --models rush-0.3b,rush-0.3b-edge,rush-0.8b --out B.json   # server load order
  python3 tests/refusal_probe.py compare A.json B.json [C.json ...]           # identical? refusal rates -> .md

Isolation = the same model's replies must be token-identical whether or not other models are loaded.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
AUDIO = ROOT / "probe" / "audio"
CLIPS = ["zh_beijing", "zh_intro", "zh_movie", "zh_math", "zh_long_answer", "pause_zh_weather", "pause_zh_movie",
         "en_paris", "en_ocean", "pause_en_paris", "pause_en_ocean"]
TICK = 2560
REFUSAL = re.compile(r"(can'?t|cannot|unable to|not able to) (assist|help)|I'?m (really |so |very )?sorry,? but|"
                     r"无法(提供|帮助|协助|回答|满足)|不能(提供|帮助|协助|回答)", re.I)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def _room_ir(rt60: float = 0.5, sr: int = 16000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0  # direct path
    return (ir / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


def conditions(w: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    noise = lambda x, snr: x + rng.standard_normal(len(x)).astype(np.float32) * _rms(x) / 10 ** (snr / 20)  # noqa: E731
    rev = fftconvolve(w, _room_ir())[: len(w) + 4000].astype(np.float32)
    rev *= _rms(w) / _rms(rev)
    return {
        "clean": w,
        "noise10dB": noise(w, 10),
        "reverb": rev,
        "farfield": noise(rev, 15) * 10 ** (-12 / 20),
        "quiet-20dB": w * 0.1 + rng.standard_normal(len(w)).astype(np.float32) * 1e-4,
        "fast1.1x": resample_poly(w, 10, 11).astype(np.float32),
    }


def run(models: list, out: Path) -> None:
    import mlx.core as mx

    from rushlive.encoder import AudioFrontend
    from rushlive.engine import DecodeConfig, Route, RushEngine, Stop

    front = AudioFrontend(dtype=mx.float16)
    engines = {}
    t0 = time.time()
    for m in models:  # same sharing as the server: one full encoder instance for every model that uses it
        engines[m] = RushEngine(model=m, quant="w8", front=front)
        engines[m].warmup()
    cfg = DecodeConfig(max_new_tokens=48, repetition_penalty=1.15, no_repeat_ngram=4, max_sentences=2)
    rows = []
    for m, eng in engines.items():
        for ci, clip in enumerate(CLIPS):
            w, sr = sf.read(str(AUDIO / f"{clip}.wav"), dtype="float32")
            assert sr == 16000
            for cond, x in conditions(w, ci).items():
                x = np.concatenate([np.zeros(TICK, np.float32), x, np.zeros(2 * TICK, np.float32)])
                k = int(np.ceil(len(x) / TICK))
                x = np.pad(x, (0, k * TICK - len(x)))
                h = eng.features(x, None, k)
                ts = eng.turn_score(h, k)
                route, text = None, ""
                for ev in eng.answer(h, k, cfg=cfg):
                    if isinstance(ev, Route):
                        route = ev.expert
                    elif isinstance(ev, Stop):
                        text = ev.text
                rows.append({"model": m, "clip": clip, "cond": cond, "p_speak_end": round(ts.p_speak, 4), "route": route,
                             "reply": text, "refusal": bool(REFUSAL.search(text))})
        print(f"{m}: {sum(r['refusal'] for r in rows if r['model'] == m)}/{sum(1 for r in rows if r['model'] == m)} refusals",
              flush=True)
    out.write_text(json.dumps({"loaded": models, "load_s": round(time.time() - t0, 1), "rows": rows}, ensure_ascii=False, indent=1))
    print("saved", out)


def compare(paths: list) -> None:
    runs = [json.loads(Path(p).read_text()) for p in paths]
    md = ["# Rush Live 拒答排查（离线 MLX、贪心、与实时会话同一 features→answer 路径）", ""]
    md += ["## 1. 加载隔离：同一模型、同一输入，单独加载 vs 三模型同进程", ""]
    by = {}
    for r in runs:
        for row in r["rows"]:
            by.setdefault((row["model"], row["clip"], row["cond"]), []).append((tuple(r["loaded"]), row["reply"]))
    for m in sorted({k[0] for k in by}):
        pairs = [v for k, v in by.items() if k[0] == m and len(v) > 1]
        if not pairs:
            continue
        same = sum(1 for v in pairs if len({t for _, t in v}) == 1)
        setups = sorted({" + ".join(s) for v in pairs for s, _ in v})
        md.append(f"- **{m}**：{same}/{len(pairs)} 条回复逐字相同（加载组合：{'；'.join(setups)}）")
    md += ["", "## 2. 拒答率（每模型 11 条问句 × 6 种声学条件）", "",
           "| 模型 | 合计 | " + " | ".join(["clean", "noise10dB", "reverb", "farfield", "quiet-20dB", "fast1.1x"]) + " |",
           "|---|---:|" + "---:|" * 6]
    rows = {}
    for r in runs:
        for row in r["rows"]:
            rows.setdefault((row["model"], row["clip"], row["cond"]), row)  # first run that has it
    conds = ["clean", "noise10dB", "reverb", "farfield", "quiet-20dB", "fast1.1x"]
    for m in ["rush-0.3b", "rush-0.8b", "rush-0.3b-edge"]:
        rs = [v for k, v in rows.items() if k[0] == m]
        if not rs:
            continue
        cells = [f"{sum(v['refusal'] for v in rs if v['cond'] == c)}/{sum(1 for v in rs if v['cond'] == c)}" for c in conds]
        md.append(f"| {m} | **{sum(v['refusal'] for v in rs)}/{len(rs)}** | " + " | ".join(cells) + " |")
    md += ["", "## 3. 拒答样例", ""]
    for (m, clip, cond), v in sorted(rows.items()):
        if v["refusal"]:
            md.append(f"- {m} · {clip} · {cond}：{v['reply'][:90]}")
    dst = ROOT / "probe" / f"refusal_{time.strftime('%Y%m%d-%H%M')}.md"
    dst.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(dst)
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.models.split(","), Path(a.out))
    else:
        compare(a.paths)


if __name__ == "__main__":
    main()
