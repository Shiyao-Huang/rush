"""Rush DualFFN adapters: one-time .pt -> safetensors conversion (provenance-stamped) + MLX modules.

An adapter = the trainable parts of a Rush checkpoint on top of a frozen base (0.3B: MNN-Pocket, 28 layers,
d 896; 0.8B: Qwen3.5, 24 layers, d 1024): one residual SwiGLU audio FFN per layer (d_ff 1024), the dual-channel
projector [h_mic; h_tts] -> d_llm, an optional FastReflexHead (4 sigmoid channels; absent in the 0.8B P1 ckpt),
and the 12 trained duplex-token embedding rows (tied LM head).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .paths import CACHE_DIR, DUPLEX_TOKENS, cached

N_ROWS = 16  # duplex_base .. duplex_base+15 (12 trained duplex tokens + 4 untrained slots)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def convert_checkpoint(ckpt: Path, duplex_base: int = 65536) -> Tuple[Path, dict]:
    """Convert a Rush .pt checkpoint to MLX safetensors under .cache/ (source file is only read)."""
    out = CACHE_DIR / "adapters" / f"{ckpt.stem}.safetensors"
    meta_path = out.with_suffix(".json")
    if not ckpt.exists():  # packaged app: converted weights only (bundled, or downloaded by the app)
        hit = cached("adapters", ckpt.stem)
        if hit is not None and hit.with_suffix(".json").exists():
            return hit, json.loads(hit.with_suffix(".json").read_text(encoding="utf-8"))
    st = ckpt.stat()
    if out.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("src_size") == st.st_size and meta.get("src_mtime") == int(st.st_mtime):
            return out, meta
    import numpy as np
    import torch

    ck = torch.load(str(ckpt), map_location="cpu")

    def arr(t):
        return mx.array(t.detach().to(torch.float32).numpy())

    w: Dict[str, mx.array] = {}
    for i, sd in enumerate(ck["audio_mlps"]):
        w[f"ffns.{i}.gate_up.weight"] = mx.concatenate([arr(sd["gate_proj.weight"]), arr(sd["up_proj.weight"])], 0)
        w[f"ffns.{i}.down.weight"] = arr(sd["down_proj.weight"])
    p = ck["projector"]
    w.update({"projector.ln0.weight": arr(p["0.weight"]), "projector.ln0.bias": arr(p["0.bias"]),
              "projector.fc1.weight": arr(p["1.weight"]), "projector.ln3.weight": arr(p["3.weight"]),
              "projector.ln3.bias": arr(p["3.bias"]), "projector.fc4.weight": arr(p["4.weight"])})
    r = ck.get("fast_reflex_head")
    if r is not None:
        w.update({"reflex.ln.weight": arr(r["net.0.weight"]), "reflex.ln.bias": arr(r["net.0.bias"]),
                  "reflex.l1.weight": arr(r["net.1.weight"]), "reflex.l1.bias": arr(r["net.1.bias"]),
                  "reflex.l2.weight": arr(r["net.3.weight"]), "reflex.l2.bias": arr(r["net.3.bias"]),
                  "reflex.l3.weight": arr(r["net.5.weight"]), "reflex.l3.bias": arr(r["net.5.bias"])})
    ids = ck.get("duplex_ids") or {}
    expected = {n: duplex_base + i for i, n in enumerate(DUPLEX_TOKENS)}
    if ids and {k: int(v) for k, v in ids.items()} != expected:
        raise ValueError(f"unexpected duplex ids in {ckpt.name}: {ids}")
    rows = np.zeros((N_ROWS, ck["duplex_emb_rows"].shape[1]), dtype=np.float32)
    rows[: ck["duplex_emb_rows"].shape[0]] = ck["duplex_emb_rows"].to(torch.float32).numpy()
    w["rows"] = mx.array(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), w)
    meta = {
        "source": ckpt.name, "src_size": st.st_size, "src_mtime": int(st.st_mtime), "src_sha256": _sha256(ckpt),
        "step": int(ck.get("step", 0)), "frontend_type": ck.get("frontend_type"),
        "audio_ffn_dim": int(ck.get("audio_ffn_dim", 1024)), "metrics": ck.get("metrics"),
        "trained_rows": int(ck["duplex_emb_rows"].shape[0]),
        "has_reflex": r is not None, "duplex_base": duplex_base, "n_layers": len(ck["audio_mlps"]),
        "d_model": int(ck["projector"]["4.weight"].shape[0]), "d_mid": int(ck["projector"]["1.weight"].shape[0]),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out, meta


class AudioFFN(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.ff = ff
        self.gate_up = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gu = self.gate_up(x)
        return self.down(nn.silu(gu[..., : self.ff]) * gu[..., self.ff:])


class Projector(nn.Module):
    def __init__(self, d_in: int = 3584, d_mid: int = 1792, d_out: int = 896) -> None:
        super().__init__()
        self.ln0 = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_mid, bias=False)
        self.ln3 = nn.LayerNorm(d_mid)
        self.fc4 = nn.Linear(d_mid, d_out, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc4(self.ln3(nn.silu(self.fc1(self.ln0(x)))))


class Reflex(nn.Module):
    """FastReflexHead: [h_mic; h_tts] -> (eou, barge_in, estop, echo_or_silence) logits."""

    def __init__(self, d_in: int = 3584, hid: int = 256) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.l1 = nn.Linear(d_in, hid)
        self.l2 = nn.Linear(hid, hid)
        self.l3 = nn.Linear(hid, 4)

    def __call__(self, x: mx.array) -> mx.array:
        return self.l3(nn.silu(self.l2(nn.silu(self.l1(self.ln(x))))))


class Adapter(nn.Module):
    def __init__(self, n_layers: int = 28, d: int = 896, ff: int = 1024, d_mid: Optional[int] = None,
                 has_reflex: bool = True, n_trained: int = 12) -> None:
        super().__init__()
        self.ffns = [AudioFFN(d, ff) for _ in range(n_layers)]
        self.projector = Projector(3584, d_mid or 2 * d, d)
        if has_reflex:
            self.reflex = Reflex(3584, 256)
        self.has_reflex = has_reflex
        self.n_trained = n_trained  # rows beyond this were never trained (padding slots)
        self.rows = mx.zeros((N_ROWS, d))

    @classmethod
    def load(cls, ckpt: Path, dtype=mx.float16, duplex_base: int = 65536) -> Tuple["Adapter", dict]:
        st_path, meta = convert_checkpoint(ckpt, duplex_base)
        a = cls(n_layers=int(meta.get("n_layers", 28)), d=int(meta.get("d_model", 896)),
                ff=int(meta.get("audio_ffn_dim", 1024)), d_mid=meta.get("d_mid"),
                has_reflex=bool(meta.get("has_reflex", True)), n_trained=int(meta.get("trained_rows", 12)))
        a.load_weights(str(st_path), strict=True)
        a.set_dtype(dtype)
        mx.eval(a.parameters())
        meta = dict(meta)
        meta["path"] = os.path.relpath(str(ckpt), str(ckpt.parent.parent))
        return a, meta
