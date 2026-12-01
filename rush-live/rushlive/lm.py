"""MLX Qwen3 (MNN-Pocket-0.3B) with residual DualFFN multi-adapter routing.

One frozen base (attention, text FFN, norms, 65,536-row tied embedding) serves any number of Rush
adapters. Text positions run only the frozen text path; audio positions add the selected adapter's
residual audio FFN — the same torch.where(mask, text + audio, text) rule as DualFFNLayer, so the text
path is bit-identical to the base model by construction.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .adapters import N_ROWS, Adapter
from .paths import BASE_DIR, BASE_VOCAB


class KVCache:
    """Growable per-context KV cache that owns its buffers (safe to fork from a shared prefix)."""

    STEP = 256

    def __init__(self, n_layers: int) -> None:
        self.keys: List[Optional[mx.array]] = [None] * n_layers
        self.values: List[Optional[mx.array]] = [None] * n_layers
        self.offset = 0

    @classmethod
    def from_prefix(cls, prefix: "KVCache") -> "KVCache":
        c = cls(len(prefix.keys))
        n = prefix.offset
        for i, (k, v) in enumerate(zip(prefix.keys, prefix.values)):
            cap = ((n + cls.STEP) // cls.STEP) * cls.STEP
            kb = mx.zeros((k.shape[0], k.shape[1], cap, k.shape[3]), dtype=k.dtype)
            vb = mx.zeros_like(kb)
            kb[..., :n, :] = k[..., :n, :]
            vb[..., :n, :] = v[..., :n, :]
            c.keys[i], c.values[i] = kb, vb
        c.offset = n
        return c

    def update(self, i: int, k: mx.array, v: mx.array, offset: int) -> Tuple[mx.array, mx.array]:
        L = k.shape[2]
        cur = self.keys[i]
        if cur is None or offset + L > cur.shape[2]:
            cap = ((offset + L + self.STEP - 1) // self.STEP) * self.STEP
            kb = mx.zeros((k.shape[0], k.shape[1], cap, k.shape[3]), dtype=k.dtype)
            vb = mx.zeros_like(kb)
            if cur is not None and offset > 0:
                kb[..., :offset, :] = cur[..., :offset, :]
                vb[..., :offset, :] = self.values[i][..., :offset, :]
            self.keys[i], self.values[i] = kb, vb
        self.keys[i][..., offset: offset + L, :] = k
        self.values[i][..., offset: offset + L, :] = v
        return self.keys[i][..., : offset + L, :], self.values[i][..., : offset + L, :]

    def truncate(self, n: int) -> None:
        self.offset = max(0, min(self.offset, n))

    def state(self) -> List[mx.array]:
        return [a for a in self.keys + self.values if a is not None]


class _Layer(nn.Module):
    def __init__(self, d: int, nh: int, nkv: int, hd: int, ff: int, eps: float, theta: float) -> None:
        super().__init__()
        self.nh, self.nkv, self.hd, self.ff = nh, nkv, hd, ff
        self.scale = 1.0 / math.sqrt(hd)
        self.input_layernorm = nn.RMSNorm(d, eps=eps)
        self.qkv = nn.Linear(d, (nh + 2 * nkv) * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, d, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=eps)
        self.k_norm = nn.RMSNorm(hd, eps=eps)
        self.rope = nn.RoPE(hd, traditional=False, base=theta)
        self.post_attention_layernorm = nn.RMSNorm(d, eps=eps)
        self.gate_up = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def __call__(self, x, i, cache: KVCache, offset: int, mask, audio_mask, audio_ffn) -> mx.array:
        B, L, _ = x.shape
        h = self.input_layernorm(x)
        qkv = self.qkv(h)
        qd, kvd = self.nh * self.hd, self.nkv * self.hd
        q = self.q_norm(qkv[..., :qd].reshape(B, L, self.nh, self.hd)).transpose(0, 2, 1, 3)
        k = self.k_norm(qkv[..., qd: qd + kvd].reshape(B, L, self.nkv, self.hd)).transpose(0, 2, 1, 3)
        v = qkv[..., qd + kvd:].reshape(B, L, self.nkv, self.hd).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        K, V = cache.update(i, k, v, offset)
        o = mx.fast.scaled_dot_product_attention(q, K, V, scale=self.scale, mask=mask)
        x = x + self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))
        h2 = self.post_attention_layernorm(x)
        gu = self.gate_up(h2)
        f = self.down(nn.silu(gu[..., : self.ff]) * gu[..., self.ff:])
        if audio_ffn is not None and audio_mask is not None:
            f = mx.where(audio_mask[None, :, None], f + audio_ffn(h2), f)
        return x + f


class RushLM(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        self.d = d
        self.n_layers = int(cfg["num_hidden_layers"])
        self.embed_tokens = nn.Embedding(BASE_VOCAB, d)
        self.layers = [
            _Layer(d, int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"]),
                   int(cfg["intermediate_size"]), float(cfg["rms_norm_eps"]), float(cfg["rope_theta"]))
            for _ in range(self.n_layers)
        ]
        self.norm = nn.RMSNorm(d, eps=float(cfg["rms_norm_eps"]))

    # ------------------------------------------------------------------ loading
    @classmethod
    def load_base(cls, dtype=mx.float16) -> Tuple["RushLM", dict]:
        cfg = json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))
        m = cls(cfg)
        w = mx.load(str(BASE_DIR / "model.safetensors"))
        emb = w["model.embed_tokens.weight"]
        tied_diff = float(mx.max(mx.abs(w["lm_head.weight"].astype(mx.float32) - emb.astype(mx.float32))).item()) \
            if "lm_head.weight" in w else 0.0
        if tied_diff != 0.0:
            raise ValueError(f"lm_head is not tied to embed_tokens (max diff {tied_diff}); untied heads unsupported")
        items = [("embed_tokens.weight", emb), ("norm.weight", w["model.norm.weight"])]
        for i in range(m.n_layers):
            p = f"model.layers.{i}."
            items += [
                (f"layers.{i}.input_layernorm.weight", w[p + "input_layernorm.weight"]),
                (f"layers.{i}.qkv.weight", mx.concatenate([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"],
                                                           w[p + "self_attn.v_proj.weight"]], 0)),
                (f"layers.{i}.o_proj.weight", w[p + "self_attn.o_proj.weight"]),
                (f"layers.{i}.q_norm.weight", w[p + "self_attn.q_norm.weight"]),
                (f"layers.{i}.k_norm.weight", w[p + "self_attn.k_norm.weight"]),
                (f"layers.{i}.post_attention_layernorm.weight", w[p + "post_attention_layernorm.weight"]),
                (f"layers.{i}.gate_up.weight", mx.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]], 0)),
                (f"layers.{i}.down.weight", w[p + "mlp.down_proj.weight"]),
            ]
        m.load_weights(items, strict=True)
        m.set_dtype(dtype)
        mx.eval(m.parameters())
        return m, {"tied_lm_head": True, "n_params": sum(v.size for k, v in w.items() if k != "lm_head.weight")}

    # ------------------------------------------------------------------ forward
    def embed(self, ids: List[int], adapter: Optional[Adapter]) -> mx.array:
        """[L] ids -> [1, L, d]; ids >= 65536 use the adapter's trained duplex rows."""
        out = []
        base_ids = [t for t in ids if t < BASE_VOCAB]
        base = self.embed_tokens(mx.array(base_ids, dtype=mx.int32)) if base_ids else None
        bi = 0
        for t in ids:
            if t < BASE_VOCAB:
                out.append(base[bi]); bi += 1
            else:
                if adapter is None:
                    raise ValueError("duplex token without adapter")
                out.append(adapter.rows[t - BASE_VOCAB].astype(base.dtype if base is not None else mx.float16))
        return mx.stack(out, 0)[None]

    def forward(self, x: mx.array, cache: KVCache, audio_mask: Optional[mx.array] = None,
                adapter: Optional[Adapter] = None) -> mx.array:
        """x: [1, L, d] embeddings -> final-normed hidden [1, L, d]; appends to cache."""
        L = x.shape[1]
        off = cache.offset
        mask = None
        if L > 1:
            qpos = mx.arange(off, off + L)[:, None]
            kpos = mx.arange(off + L)[None, :]
            mask = kpos <= qpos
        if audio_mask is not None and not bool(mx.any(audio_mask).item()):
            audio_mask = None
        for i, layer in enumerate(self.layers):
            ffn = adapter.ffns[i] if (adapter is not None and audio_mask is not None) else None
            x = layer(x, i, cache, off, mask, audio_mask, ffn)
        cache.offset = off + L
        return self.norm(x)

    def logits(self, h: mx.array, adapter: Optional[Adapter] = None) -> mx.array:
        """h [..., d] -> [..., 65536] (+16 adapter duplex rows when an adapter is given; tied head)."""
        base = self.embed_tokens.as_linear(h)
        if adapter is None:
            return base
        return mx.concatenate([base, h @ adapter.rows.astype(h.dtype).T], axis=-1)

    def new_cache(self) -> KVCache:
        return KVCache(self.n_layers)


def quantize_model(lm: RushLM, adapters: Dict[str, Adapter], bits: int, group_size: int = 64) -> None:
    """Quantize base linear layers + embedding and the adapters' audio FFNs; norms, projector and
    FastReflex stay in float (they are tiny and precision-sensitive)."""
    if bits >= 16:
        return
    nn.quantize(lm, group_size=group_size, bits=bits,
                class_predicate=lambda p, m: isinstance(m, (nn.Linear, nn.Embedding)))
    for a in adapters.values():
        for f in a.ffns:
            nn.quantize(f, group_size=group_size, bits=bits, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    mx.eval(lm.parameters(), *[a.parameters() for a in adapters.values()])


def tree_nbytes(module: nn.Module) -> int:
    from mlx.utils import tree_flatten

    return sum(v.nbytes for _, v in tree_flatten(module.parameters()))


ROWS = N_ROWS
