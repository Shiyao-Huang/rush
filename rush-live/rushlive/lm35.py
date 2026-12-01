"""MLX Qwen3.5 text model (Rush-0.8B base) with residual DualFFN multi-adapter routing.

Mirrors transformers 5.x models/qwen3_5/modeling_qwen3_5.py (text path):
  * 24 layers, layer_types: 3x GatedDeltaNet ("linear_attention") then 1x gated full attention, repeated.
  * Zero-centred RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w)   (folded to an effective weight at load time).
  * Full attention: q_proj -> [query | gate] per head, QK-RMSNorm, RoPE on the first 25% of head_dim
    (theta 1e7; interleaved mRoPE collapses to plain RoPE for text-only positions), out * sigmoid(gate).
  * GatedDeltaNet: depthwise causal conv(4) + SiLU on [q|k|v], L2-normed q/k, beta = sigmoid(b),
    g = -exp(A_log) * softplus(a + dt_bias), decayed delta-rule state (fp32), gated RMSNorm with z.
DualFFN rule as in the 0.3B port: text positions = frozen base only; audio positions add the adapter's FFN.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .adapters import Adapter
from .lm import KVCache

F32 = mx.float32


# ---------------------------------------------------------------------------------------------- cache
class HybridCache:
    """KV buffers for full-attention layers + (conv_state, recurrent_state) for GatedDeltaNet layers.

    Recurrent states cannot be rolled back, so contexts are only ever forked from a prefix and extended."""

    def __init__(self, layer_types: List[str]) -> None:
        self.layer_types = layer_types
        self.kv = KVCache(len(layer_types))
        self.conv: List[Optional[mx.array]] = [None] * len(layer_types)
        self.rec: List[Optional[mx.array]] = [None] * len(layer_types)

    @property
    def offset(self) -> int:
        return self.kv.offset

    @offset.setter
    def offset(self, v: int) -> None:
        self.kv.offset = v

    @classmethod
    def from_prefix(cls, prefix: "HybridCache") -> "HybridCache":
        c = cls(prefix.layer_types)
        n = prefix.kv.offset
        for i, t in enumerate(prefix.layer_types):
            if t == "full_attention":
                k, v = prefix.kv.keys[i], prefix.kv.values[i]
                cap = ((n + KVCache.STEP) // KVCache.STEP) * KVCache.STEP
                kb = mx.zeros((k.shape[0], k.shape[1], cap, k.shape[3]), dtype=k.dtype)
                vb = mx.zeros_like(kb)
                kb[..., :n, :] = k[..., :n, :]
                vb[..., :n, :] = v[..., :n, :]
                c.kv.keys[i], c.kv.values[i] = kb, vb
            else:  # arrays are immutable values: sharing them is safe, updates rebind
                c.conv[i], c.rec[i] = prefix.conv[i], prefix.rec[i]
        c.kv.offset = n
        return c

    def state(self) -> List[mx.array]:
        return self.kv.state() + [a for a in self.conv + self.rec if a is not None]


# ---------------------------------------------------------------------------------------------- blocks
class RMSNorm(nn.Module):
    """weight holds the *effective* scale (1 + w for zero-centred checkpoints)."""

    def __init__(self, d: int, eps: float) -> None:
        super().__init__()
        self.weight = mx.ones((d,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class GatedAttention(nn.Module):
    def __init__(self, d: int, nh: int, nkv: int, hd: int, rot: int, theta: float, eps: float) -> None:
        super().__init__()
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.scale = hd ** -0.5
        self.q_proj = nn.Linear(d, nh * hd * 2, bias=False)
        self.k_proj = nn.Linear(d, nkv * hd, bias=False)
        self.v_proj = nn.Linear(d, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, eps)
        self.k_norm = RMSNorm(hd, eps)
        self.rope = nn.RoPE(rot, traditional=False, base=theta)

    def __call__(self, x, i: int, cache: HybridCache, offset: int, mask) -> mx.array:
        B, L, _ = x.shape
        qg = self.q_proj(x).reshape(B, L, self.nh, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:].reshape(B, L, self.nh * self.hd)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, self.nkv, self.hd)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.nkv, self.hd).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        K, V = cache.kv.update(i, k, v, offset)
        o = mx.fast.scaled_dot_product_attention(q, K, V, scale=self.scale, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(B, L, -1) * mx.sigmoid(gate)
        return self.o_proj(o)


def _l2norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


def _unit_lower_inverse(n_strict: mx.array, size: int) -> mx.array:
    """(I + N)^-1 for strictly-lower-triangular N via LAPACK trtri on the CPU stream (unified memory: no copy).

    Do NOT replace with the algebraically exact product prod_m (I + (-N)^(2^m)): when neighbouring keys are nearly
    parallel (repeated phrases), its intermediate powers hold huge alternating entries and fp32 cancellation gives
    errors ~1e10 while the true inverse is bounded by ~1 (measured 2026-11-30)."""
    return mx.linalg.tri_inv(mx.eye(size, dtype=n_strict.dtype) + n_strict, upper=False, stream=mx.cpu)


def gated_delta_chunk(q, k, v, g, beta, S0, chunk: int = 64):
    """Chunked gated delta rule (== torch_chunk_gated_delta_rule). q,k [B,L,H,Dk] (q pre-scaled, both L2-normed),
    v [B,L,H,Dv], g/beta [B,L,H], S0 [B,H,Dk,Dv]; all float32. Returns (o [B,L,H,Dv], S [B,H,Dk,Dv])."""
    B, L, H, Dk = k.shape
    Dv = v.shape[-1]
    q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    g, beta = g.transpose(0, 2, 1), beta.transpose(0, 2, 1)
    pad = (-L) % chunk
    if pad:
        q, k, v = (mx.pad(t, [(0, 0), (0, 0), (0, pad), (0, 0)]) for t in (q, k, v))
        g, beta = (mx.pad(t, [(0, 0), (0, 0), (0, pad)]) for t in (g, beta))
    N = (L + pad) // chunk
    k_beta = k * beta[..., None]
    v_beta = v * beta[..., None]
    q, k, k_beta, v_beta = (t.reshape(B, H, N, chunk, t.shape[-1]) for t in (q, k, k_beta, v_beta))
    cum = mx.cumsum(g.reshape(B, H, N, chunk), axis=-1)
    idx = mx.arange(chunk)
    lower = idx[:, None] >= idx[None, :]
    strict = idx[:, None] > idx[None, :]
    diff = cum[..., :, None] - cum[..., None, :]
    decay = mx.where(lower, mx.exp(mx.where(lower, diff, 0.0)), 0.0)
    kt = k.swapaxes(-1, -2)
    ut = (k_beta @ kt) * decay
    attn = (q @ kt) * decay
    inv = _unit_lower_inverse(mx.where(strict, ut, 0.0), chunk)
    new_values = inv @ v_beta
    k_cumdecay = inv @ (k_beta * mx.exp(cum)[..., None])
    q_d = q * mx.exp(cum)[..., None]
    k_d = k * mx.exp(cum[..., -1:] - cum)[..., None]
    chunk_decay = mx.exp(cum[..., -1])[..., None, None]
    S = S0
    outs = []
    for c in range(N):
        v_new = new_values[:, :, c] - k_cumdecay[:, :, c] @ S
        outs.append(q_d[:, :, c] @ S + attn[:, :, c] @ v_new)
        S = S * chunk_decay[:, :, c] + k_d[:, :, c].swapaxes(-1, -2) @ v_new
    o = mx.concatenate(outs, axis=2)[:, :, :L] if N > 1 else outs[0][:, :, :L]
    return o.transpose(0, 2, 1, 3), S


def gated_delta_step(q, k, v, g, beta, S):
    """Single-token recurrent update (== torch_recurrent_gated_delta_rule with L=1)."""
    q, k, v = q[:, 0], k[:, 0], v[:, 0]  # [B,H,D]
    S = S * mx.exp(g[:, 0])[..., None, None]
    kv_mem = (k[:, :, None, :] @ S)[:, :, 0]
    delta = (v - kv_mem) * beta[:, 0][..., None]
    S = S + k[..., :, None] * delta[..., None, :]
    o = (q[:, :, None, :] @ S)[:, :, 0]
    return o[:, None], S


class GatedDeltaNet(nn.Module):
    def __init__(self, d: int, nk: int, nv: int, dk: int, dv: int, kernel: int, eps: float) -> None:
        super().__init__()
        self.nk, self.nv, self.dk, self.dv, self.kernel, self.eps = nk, nv, dk, dv, kernel, eps
        self.conv_dim = 2 * nk * dk + nv * dv
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, nv * dv, bias=False)
        self.in_proj_b = nn.Linear(d, nv, bias=False)
        self.in_proj_a = nn.Linear(d, nv, bias=False)
        self.conv_w = mx.zeros((self.conv_dim, kernel))
        self.dt_bias = mx.zeros((nv,))
        self.A_log = mx.zeros((nv,))
        self.norm_w = mx.ones((dv,))
        self.out_proj = nn.Linear(nv * dv, d, bias=False)

    def __call__(self, x, i: int, cache: HybridCache) -> mx.array:
        B, L, _ = x.shape
        dt = x.dtype
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, L, self.nv, self.dv)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)
        prev = cache.conv[i]
        if prev is None:
            prev = mx.zeros((B, self.kernel - 1, self.conv_dim), dtype=qkv.dtype)
        conv_in = mx.concatenate([prev, qkv], axis=1)
        cache.conv[i] = conv_in[:, -(self.kernel - 1):, :]
        w = self.conv_w.astype(qkv.dtype)
        out = conv_in[:, 0:L, :] * w[:, 0]
        for j in range(1, self.kernel):
            out = out + conv_in[:, j: j + L, :] * w[:, j]
        out = nn.silu(out)
        kd = self.nk * self.dk
        q = out[..., :kd].reshape(B, L, self.nk, self.dk).astype(F32)
        k = out[..., kd: 2 * kd].reshape(B, L, self.nk, self.dk).astype(F32)
        v = out[..., 2 * kd:].reshape(B, L, self.nv, self.dv).astype(F32)
        if self.nv != self.nk:
            rep = self.nv // self.nk
            q, k = mx.repeat(q, rep, axis=2), mx.repeat(k, rep, axis=2)
        beta = mx.sigmoid(b.astype(F32))
        g = -mx.exp(self.A_log.astype(F32)) * nn.softplus(a.astype(F32) + self.dt_bias.astype(F32))
        q = _l2norm(q) * (self.dk ** -0.5)
        k = _l2norm(k)
        S = cache.rec[i]
        if S is None:
            S = mx.zeros((B, self.nv, self.dk, self.dv), dtype=F32)
        if L == 1:
            o, S = gated_delta_step(q, k, v, g, beta, S)
        else:
            o, S = gated_delta_chunk(q, k, v, g, beta, S)
        cache.rec[i] = S
        # Gated RMSNorm (per value head): norm in fp32, weight in model dtype, * silu(z) in fp32
        o = mx.fast.rms_norm(o, self.norm_w.astype(F32), self.eps)
        o = o * nn.silu(z.astype(F32))
        return self.out_proj(o.reshape(B, L, self.nv * self.dv).astype(dt))


class Layer35(nn.Module):
    def __init__(self, kind: str, cfg: dict) -> None:
        super().__init__()
        d, eps = int(cfg["hidden_size"]), float(cfg["rms_norm_eps"])
        self.kind = kind
        self.input_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        if kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(d, int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"]),
                                             int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"]),
                                             int(cfg["linear_conv_kernel_dim"]), eps)
        else:
            rp = cfg["rope_parameters"]
            hd = int(cfg["head_dim"])
            self.self_attn = GatedAttention(d, int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), hd,
                                            int(hd * float(rp.get("partial_rotary_factor", 1.0))),
                                            float(rp["rope_theta"]), eps)
        ff = int(cfg["intermediate_size"])
        self.ff = ff
        self.gate_up = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def __call__(self, x, i, cache, offset, mask, audio_mask, audio_ffn) -> mx.array:
        h = self.input_layernorm(x)
        if self.kind == "linear_attention":
            x = x + self.linear_attn(h, i, cache)
        else:
            x = x + self.self_attn(h, i, cache, offset, mask)
        h2 = self.post_attention_layernorm(x)
        gu = self.gate_up(h2)
        f = self.down(nn.silu(gu[..., : self.ff]) * gu[..., self.ff:])
        if audio_ffn is not None and audio_mask is not None:
            f = mx.where(audio_mask[None, :, None], f + audio_ffn(h2), f)
        return x + f


class Rush35LM(nn.Module):
    """Same interface as lm.RushLM (embed / forward / logits / new_cache / fork)."""

    arch = "qwen3_5"

    def __init__(self, cfg: dict, duplex_base: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.d = int(cfg["hidden_size"])
        self.vocab = int(cfg["vocab_size"])
        self.layer_types = list(cfg["layer_types"])
        self.n_layers = len(self.layer_types)
        self.duplex_base = duplex_base
        self.embed_tokens = nn.Embedding(self.vocab, self.d)
        self.layers = [Layer35(t, cfg) for t in self.layer_types]
        self.norm = RMSNorm(self.d, float(cfg["rms_norm_eps"]))

    # ------------------------------------------------------------------ loading
    @classmethod
    def load_base(cls, base_dir: Path, duplex_base: int, dtype=mx.float16) -> Tuple["Rush35LM", dict]:
        cfg_all = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
        cfg = cfg_all.get("text_config", cfg_all)
        m = cls(cfg, duplex_base)
        w: Dict[str, mx.array] = {}
        for f in sorted(base_dir.glob("*.safetensors")):
            w.update(mx.load(str(f)))
        pre = "model.language_model."
        zc = lambda t: (1.0 + t.astype(F32))  # noqa: E731  zero-centred norm -> effective weight
        items = [("embed_tokens.weight", w[pre + "embed_tokens.weight"]), ("norm.weight", zc(w[pre + "norm.weight"]))]
        for i, kind in enumerate(m.layer_types):
            p = f"{pre}layers.{i}."
            q = f"layers.{i}."
            items += [(q + "input_layernorm.weight", zc(w[p + "input_layernorm.weight"])),
                      (q + "post_attention_layernorm.weight", zc(w[p + "post_attention_layernorm.weight"])),
                      (q + "gate_up.weight", mx.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]], 0)),
                      (q + "down.weight", w[p + "mlp.down_proj.weight"])]
            if kind == "linear_attention":
                la = p + "linear_attn."
                items += [(q + "linear_attn.in_proj_qkv.weight", w[la + "in_proj_qkv.weight"]),
                          (q + "linear_attn.in_proj_z.weight", w[la + "in_proj_z.weight"]),
                          (q + "linear_attn.in_proj_b.weight", w[la + "in_proj_b.weight"]),
                          (q + "linear_attn.in_proj_a.weight", w[la + "in_proj_a.weight"]),
                          (q + "linear_attn.conv_w", w[la + "conv1d.weight"].reshape(m.layers[i].linear_attn.conv_dim, -1)),
                          (q + "linear_attn.dt_bias", w[la + "dt_bias"]),
                          (q + "linear_attn.A_log", w[la + "A_log"]),
                          (q + "linear_attn.norm_w", w[la + "norm.weight"]),
                          (q + "linear_attn.out_proj.weight", w[la + "out_proj.weight"])]
            else:
                sa = p + "self_attn."
                items += [(q + "self_attn.q_proj.weight", w[sa + "q_proj.weight"]),
                          (q + "self_attn.k_proj.weight", w[sa + "k_proj.weight"]),
                          (q + "self_attn.v_proj.weight", w[sa + "v_proj.weight"]),
                          (q + "self_attn.o_proj.weight", w[sa + "o_proj.weight"]),
                          (q + "self_attn.q_norm.weight", zc(w[sa + "q_norm.weight"])),
                          (q + "self_attn.k_norm.weight", zc(w[sa + "k_norm.weight"]))]
        m.load_weights(items, strict=True)
        m.set_dtype(dtype)
        # keep the recurrent-path scalars in fp32 (the reference computes g, beta and the state in fp32)
        for layer in m.layers:
            if layer.kind == "linear_attention":
                la = layer.linear_attn
                la.dt_bias, la.A_log = la.dt_bias.astype(F32), la.A_log.astype(F32)
        mx.eval(m.parameters())
        n = sum(v.size for k, v in w.items() if k.startswith(pre) and "mtp" not in k)
        return m, {"tied_lm_head": True, "n_params": int(n)}

    # ------------------------------------------------------------------ forward
    def embed(self, ids: List[int], adapter: Optional[Adapter]) -> mx.array:
        """ids in [duplex_base, duplex_base + rows) take the adapter's trained duplex rows."""
        x = self.embed_tokens(mx.array(ids, dtype=mx.int32))
        if adapter is not None and any(self.duplex_base <= t < self.duplex_base + adapter.rows.shape[0] for t in ids):
            rows = adapter.rows.astype(x.dtype)
            sel = [t - self.duplex_base if self.duplex_base <= t < self.duplex_base + rows.shape[0] else -1 for t in ids]
            sel_arr = mx.array([max(s, 0) for s in sel])
            use = mx.array([s >= 0 for s in sel])[:, None]
            x = mx.where(use, rows[sel_arr], x)
        return x[None]

    def forward(self, x: mx.array, cache: HybridCache, audio_mask: Optional[mx.array] = None,
                adapter: Optional[Adapter] = None) -> mx.array:
        L = x.shape[1]
        off = cache.offset
        mask = None
        if L > 1:
            mask = mx.arange(off + L)[None, :] <= mx.arange(off, off + L)[:, None]
        if audio_mask is not None and not bool(mx.any(audio_mask).item()):
            audio_mask = None
        for i, layer in enumerate(self.layers):
            ffn = adapter.ffns[i] if (adapter is not None and audio_mask is not None) else None
            x = layer(x, i, cache, off, mask, audio_mask, ffn)
        cache.offset = off + L
        return self.norm(x)

    def logits(self, h: mx.array, adapter: Optional[Adapter] = None) -> mx.array:
        """Tied head over the full vocab; with an adapter, its trained duplex rows replace the base rows."""
        base = self.embed_tokens.as_linear(h)
        if adapter is None:
            return base
        r = adapter.n_trained
        lo, hi = self.duplex_base, self.duplex_base + r
        dup = h @ adapter.rows[:r].astype(h.dtype).T
        return mx.concatenate([base[..., :lo], dup, base[..., hi:]], axis=-1)

    def new_cache(self) -> HybridCache:
        return HybridCache(self.layer_types)

    @staticmethod
    def fork(prefix: HybridCache) -> HybridCache:
        return HybridCache.from_prefix(prefix)
