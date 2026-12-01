#!/usr/bin/env python3
"""Dump h_cat = [h_mic; h_tts] features (MLX encoder, fp32 = bit-faithful to PyTorch) for reference runs.

Writes .cache/feats/<name>.npy + index.json. Each item: clip, lead/tail silence, deterministic -60 dBFS floor.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rushlive.encoder import AudioFrontend  # noqa: E402
from rushlive.paths import CACHE_DIR, SAMPLES_DIR, TICK_SAMPLES  # noqa: E402

ITEMS = [  # (name, clip, lead_s, tail_s, truncate_frac)
    ("zh_beijing", "zh_beijing.wav", 0.0, 0.0, 1.0),
    ("en_paris", "en_paris.wav", 0.0, 0.0, 1.0),
    ("zh_movie", "zh_movie.wav", 0.0, 0.0, 1.0),
    ("zh_intro", "zh_intro.wav", 0.0, 0.0, 1.0),
    ("en_ocean", "en_ocean.wav", 0.0, 0.0, 1.0),
    ("zh_math", "zh_math.wav", 0.0, 0.0, 1.0),
    ("ctrl_zh_beijing", "zh_beijing.wav", 0.5, 0.8, 1.0),
    ("ctrl_en_paris", "en_paris.wav", 0.5, 0.8, 1.0),
    ("ctrl_zh_movie", "zh_movie.wav", 0.5, 0.8, 1.0),
]


def build(clip: str, lead: float, tail: float, frac: float, seed: int) -> np.ndarray:
    w = sf.read(str(SAMPLES_DIR / clip), dtype="float32")[0]
    w = w[: int(len(w) * frac)]
    s = np.concatenate([np.zeros(int(lead * 16000), np.float32), w, np.zeros(int(tail * 16000), np.float32)])
    if lead or tail:
        s = s + np.random.default_rng(seed).standard_normal(len(s)).astype(np.float32) * 1e-3
    k = max(2, int(math.ceil(len(s) / TICK_SAMPLES)))
    return np.pad(s, (0, k * TICK_SAMPLES - len(s))), k


def main() -> None:
    out = CACHE_DIR / "feats"
    out.mkdir(parents=True, exist_ok=True)
    fe = AudioFrontend(dtype=mx.float32)
    index = {}
    for i, (name, clip, lead, tail, frac) in enumerate(ITEMS):
        wav, k = build(clip, lead, tail, frac, seed=100 + i)
        h = np.array(fe.encode_dual(wav, None, k)[:k].astype(mx.float32))
        np.save(out / f"{name}.npy", h)
        index[name] = {"clip": clip, "k": int(k), "lead": lead, "tail": tail, "frac": frac}
        print(name, h.shape)
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
