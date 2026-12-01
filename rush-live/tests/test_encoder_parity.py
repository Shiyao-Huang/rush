#!/usr/bin/env python3
"""Parity: MLX Qwen3-ASR frontend vs the PyTorch reference (fp32, CPU) on real clips."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rushlive.encoder import AudioFrontend  # noqa: E402
from rushlive.mel import log_mel  # noqa: E402
from rushlive.paths import AUDIO_PKG, QX, SAMPLES_DIR, TICK_SAMPLES  # noqa: E402

sys.path.insert(0, str(QX / "native-duplex-pretrain" / "models"))
sys.path.insert(0, str(QX / "native-duplex-pretrain" / "data"))
sys.path.insert(0, str(AUDIO_PKG))
from dualffn_duplex_pretrain import Qwen3ASR625HzFrontend, pad_to_ticks  # noqa: E402


def main() -> int:
    ref = Qwen3ASR625HzFrontend(str(AUDIO_PKG), dtype=torch.float32).eval()
    ok = True
    fronts = {name: AudioFrontend(dtype=dt) for name, dt in (("fp32", mx.float32), ("fp16", mx.float16), ("bf16", mx.bfloat16))}
    for clip in ("zh_beijing.wav", "en_paris.wav", "zh_long_answer.wav", "bc_en.wav"):
        wav = sf.read(str(SAMPLES_DIR / clip), dtype="float32")[0]
        for extra in (0.0, 9.0):  # 9 s of tail exercises multi-window (>8 s) attention
            w = np.concatenate([wav, np.zeros(int(extra * 16000), np.float32)]) if extra else wav
            wp, k = pad_to_ticks(w, min_ticks=2, max_ticks=200)
            with torch.no_grad():
                feats_ref = ref._gpu_whisper_log_mel(torch.from_numpy(wp)[None])[0].numpy()
                h_ref = ref(torch.from_numpy(wp)[None], active_lengths=[k])[0].numpy()
            mel = log_mel(wp)
            mel_err = float(np.abs(mel - feats_ref).max())
            line = f"{clip:20s} +{extra:3.0f}s ticks={k:3d} ref={tuple(h_ref.shape)} mel_max_err={mel_err:.2e}"
            for name, fr in fronts.items():
                t0 = time.perf_counter()
                h = fr.encode_wav(wp, k)
                mx.eval(h)
                ms = (time.perf_counter() - t0) * 1000
                h = np.array(h.astype(mx.float32))
                if h.shape != h_ref.shape:
                    line += f" | {name}: SHAPE {h.shape}"
                    ok = False
                    continue
                err = np.abs(h - h_ref)
                cos = float((h * h_ref).sum() / (np.linalg.norm(h) * np.linalg.norm(h_ref) + 1e-9))
                line += f" | {name}: max={err.max():.3f} mean={err.mean():.4f} cos={cos:.6f} {ms:.1f}ms"
                if name == "fp32" and (err.max() > 2e-2 or cos < 0.99999):
                    ok = False
            print(line)
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
