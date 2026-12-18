"""Pure Apple Silicon MLX implementation of ZeroInitHiddenBridge v2 (2048 -> 854 -> 2048 SwiGLU + L2 Soft-Cap)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


class MLXRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (xf * inv * self.weight.astype(mx.float32)).astype(x.dtype)


class MLXZeroInitHiddenBridge(nn.Module):
    """~5.25M SwiGLU Residual Bridge v2 with tanh Per-Token L2 Soft-Cap (`max_delta_ratio=0.10`)."""

    def __init__(
        self,
        thinker_hidden_size: int = 2048,
        talker_text_hidden_size: int = 2048,
        bottleneck_dim: int = 854,
        max_residual_scale: float = 1.0,
        max_delta_ratio: float = 0.10,
    ) -> None:
        super().__init__()
        self.max_residual_scale = float(max_residual_scale)
        self.max_delta_ratio = float(max_delta_ratio)
        self.in_norm = MLXRMSNorm(thinker_hidden_size)
        self.gate_proj = nn.Linear(thinker_hidden_size, bottleneck_dim, bias=False)
        self.up_proj = nn.Linear(thinker_hidden_size, bottleneck_dim, bias=False)
        self.down_proj = nn.Linear(bottleneck_dim, talker_text_hidden_size, bias=False)
        self.res_alpha = mx.ones((1,), dtype=mx.float32)

    def __call__(self, talker_text_emb: mx.array, h_thinker: mx.array) -> Tuple[mx.array, float, float]:
        """Return `(fused_text_emb, max_ratio, mean_ratio)` with per-token L2 soft-cap."""
        h = self.in_norm(h_thinker.astype(mx.float32))
        delta = self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))
        scale = mx.tanh(self.res_alpha.astype(mx.float32)) * self.max_residual_scale
        raw_delta = scale * delta.astype(mx.float32)

        emb_f = talker_text_emb.astype(mx.float32)
        emb_norm = mx.maximum(mx.linalg.norm(emb_f, axis=-1, keepdims=True), 1e-6)
        delta_norm = mx.linalg.norm(raw_delta, axis=-1, keepdims=True)
        ratio = delta_norm / emb_norm

        cap = self.max_delta_ratio
        if cap <= 0.0:
            return talker_text_emb, 0.0, 0.0
        eff_ratio = cap * mx.tanh(ratio / cap)
        gain = eff_ratio / mx.maximum(ratio, 1e-8)
        capped_delta = mx.where(delta_norm > 0.0, raw_delta * gain, raw_delta)

        actual_ratio = mx.linalg.norm(capped_delta, axis=-1) / mx.squeeze(emb_norm, axis=-1)
        mx.eval(actual_ratio)
        max_r = float(mx.max(actual_ratio).item())
        mean_r = float(mx.mean(actual_ratio).item())
        fused = (emb_f + capped_delta).astype(talker_text_emb.dtype)
        return fused, max_r, mean_r


def align_hidden_to_target_len(h_thinker: mx.array, target_len: int) -> mx.array:
    """Align `[1, T_src, D]` (or `[T_src, D]`) to `[1, target_len, D]`."""
    h = h_thinker if h_thinker.ndim == 3 else h_thinker[None, :, :]
    src_len = int(h.shape[1])
    if src_len == target_len:
        return h
    if src_len == 0 or target_len <= 0:
        return mx.zeros((1, max(0, target_len), int(h.shape[-1])), dtype=h.dtype)
    idx = mx.array([min(src_len - 1, int(i * src_len / target_len)) for i in range(target_len)], dtype=mx.int32)
    return h[:, idx, :]


def align_hidden_by_char_spans(
    h_thinker: mx.array,
    src_pieces: list[str],
    target_pieces: list[str],
) -> mx.array:
    """Align `[1, T_src, D]` to `len(target_pieces)` by character-span overlap.

    Avoids index drift when Thinker (Qwen3.5) and Talker (Qwen3-TTS) tokenize
    digits/units (e.g. `26℃`, `50%`) differently. Falls back to uniform
    index alignment if character lengths mismatch.
    """
    h = h_thinker if h_thinker.ndim == 3 else h_thinker[None, :, :]
    src_len = int(h.shape[1])
    tgt_len = len(target_pieces)
    if src_len == 0 or tgt_len <= 0:
        return mx.zeros((1, max(0, tgt_len), int(h.shape[-1])), dtype=h.dtype)
    if len(src_pieces) != src_len:
        return align_hidden_to_target_len(h, tgt_len)
    src_spans: list[tuple[int, int]] = []
    pos = 0
    for p in src_pieces:
        n = max(1, len(p))
        src_spans.append((pos, pos + n))
        pos += n
    src_total = max(1, pos)
    tgt_total = max(1, sum(max(1, len(p)) for p in target_pieces))
    idx_list: list[int] = []
    t_pos = 0
    for tp in target_pieces:
        t_n = max(1, len(tp))
        t_mid = (t_pos + 0.5 * t_n) * (src_total / tgt_total)
        t_pos += t_n
        best_i = 0
        best_d = 1e18
        for i, (a, b) in enumerate(src_spans):
            if a <= t_mid < b:
                best_i = i
                break
            d = abs(0.5 * (a + b) - t_mid)
            if d < best_d:
                best_d = d
                best_i = i
        idx_list.append(best_i)
    return h[:, mx.array(idx_list, dtype=mx.int32), :]


def load_hidden_bridge(
    weights_path: str | Path,
    max_delta_ratio: float = 0.10,
    expected_sha256: Optional[str] = None,
) -> Tuple[MLXZeroInitHiddenBridge, str]:
    p = Path(weights_path)
    if not p.is_file():
        raise FileNotFoundError(f"HiddenBridge weights not found: {p}")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if expected_sha256 and sha != expected_sha256:
        raise ValueError(f"HiddenBridge sha256 mismatch: got {sha}, expected {expected_sha256}")
    raw = mx.load(str(p))
    bridge = MLXZeroInitHiddenBridge(max_delta_ratio=max_delta_ratio)
    bridge.in_norm.weight = raw["in_norm.weight"].astype(mx.float32)
    bridge.gate_proj.weight = raw["gate_proj.weight"].astype(mx.float32)
    bridge.up_proj.weight = raw["up_proj.weight"].astype(mx.float32)
    bridge.down_proj.weight = raw["down_proj.weight"].astype(mx.float32)
    bridge.res_alpha = raw["res_alpha"].astype(mx.float32)
    mx.eval(bridge.parameters())
    return bridge, sha
