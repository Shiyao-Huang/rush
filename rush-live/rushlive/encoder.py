"""MLX port of the frozen Qwen3-ASR audio encoder (185M) + the 6.25 Hz stack=2 frontend.

Mirrors local_weights/audio_pkg/modeling_qwen3_asr_encoder.py::_forward_single exactly:
100-frame mel chunks -> 3x Conv2d(s=2,p=1)+GELU -> Linear(7680->896) + per-chunk sinusoid positions
-> keep valid frames -> 18 pre-LN layers with block-local (non-causal) attention over 104-frame windows
-> ln_post -> pad to even -> stack pairs -> [T_6.25Hz, 1792].
"""
from __future__ import annotations

import json
import math
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .mel import log_mel
from .paths import AUDIO_PKG, TICK_SAMPLES

CHUNK = 100  # mel frames per conv chunk (n_window * 2)


def _post_cnn(n: int) -> int:
    for _ in range(3):
        n = (n - 1) // 2 + 1 if n > 0 else 0
    return n


def _sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> np.ndarray:
    inc = np.log(max_timescale) / (channels // 2 - 1)
    inv = np.exp(-inc * np.arange(channels // 2, dtype=np.float32))
    t = np.arange(length, dtype=np.float32)[:, None] * inv[None, :]
    return np.concatenate([np.sin(t), np.cos(t)], axis=1).astype(np.float32)


class _Attn(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.scale = self.hd ** -0.5
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=True)

    def __call__(self, x: mx.array, windows: List[Tuple[int, int]]) -> mx.array:
        L = x.shape[0]
        q = self.q_proj(x).reshape(L, self.heads, self.hd).transpose(1, 0, 2)[None]
        k = self.k_proj(x).reshape(L, self.heads, self.hd).transpose(1, 0, 2)[None]
        v = self.v_proj(x).reshape(L, self.heads, self.hd).transpose(1, 0, 2)[None]
        if len(windows) == 1:
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            o = mx.concatenate(
                [mx.fast.scaled_dot_product_attention(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], scale=self.scale)
                 for a, b in windows],
                axis=2,
            )
        return self.out_proj(o[0].transpose(1, 0, 2).reshape(L, -1))


class _Layer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int) -> None:
        super().__init__()
        self.self_attn = _Attn(d, heads)
        self.self_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn)
        self.fc2 = nn.Linear(ffn, d)
        self.final_layer_norm = nn.LayerNorm(d)

    def __call__(self, x: mx.array, windows: List[Tuple[int, int]], clamp: bool) -> mx.array:
        x = x + self.self_attn(self.self_attn_layer_norm(x), windows)
        x = x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))
        if clamp:
            c = 65504.0 - 1000.0
            x = mx.clip(x, -c, c)
        return x


class Qwen3ASREncoderMLX(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = int(cfg["d_model"])
        dh = int(cfg["downsample_hidden_size"])
        self.d = d
        self.n_window = int(cfg["n_window"])
        self.n_window_infer = int(cfg["n_window_infer"])
        self.conv2d1 = nn.Conv2d(1, dh, 3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(dh, dh, 3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(dh, dh, 3, stride=2, padding=1)
        f_out = (((int(cfg["num_mel_bins"]) + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = nn.Linear(dh * f_out, d, bias=False)
        self.layers = [_Layer(d, int(cfg["encoder_attention_heads"]), int(cfg["encoder_ffn_dim"]))
                       for _ in range(int(cfg["encoder_layers"]))]
        self.ln_post = nn.LayerNorm(d)
        self._pos = mx.array(_sinusoids(int(cfg["max_position_embeddings"]), d))

    def __call__(self, feats: mx.array, n_valid: int) -> mx.array:
        """feats: [128, T_pad] (T_pad multiple of 100) with n_valid real frames -> [L, d]."""
        n_mel, t_pad = feats.shape
        n_chunks = t_pad // CHUNK
        x = feats.reshape(n_mel, n_chunks, CHUNK).transpose(1, 0, 2)[..., None]  # [N, F, T, 1]
        x = nn.gelu(self.conv2d1(x))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))  # [N, F', T', C]
        N, Fp, Tp, C = x.shape
        x = x.transpose(0, 2, 3, 1).reshape(N, Tp, C * Fp)  # == torch permute(0,3,1,2).view(N, T', C*F')
        x = self.conv_out(x) + self._pos[:Tp].astype(x.dtype)
        valid = [_post_cnn(min(CHUNK, n_valid - i * CHUNK)) for i in range(n_chunks)]
        h = mx.concatenate([x[i, :v] for i, v in enumerate(valid) if v > 0], axis=0)
        L = h.shape[0]
        max_after = max(valid)
        win = max_after * (self.n_window_infer // (self.n_window * 2))
        windows, a = [], 0
        while a < L:
            b = min(L, a + win)
            windows.append((a, b))
            a = b
        clamp = h.dtype == mx.float16
        for layer in self.layers:
            h = layer(h, windows, clamp)
        return self.ln_post(h)


def _load_pruned(path):
    """-> (mlx weight dict with 'audio_tower.' keys, keep_layers) from a .pt holding a pruned encoder."""
    from pathlib import Path as _P

    from .paths import CACHE_DIR

    path = _P(path)
    out = CACHE_DIR / "encoders" / f"{path.stem}.safetensors"
    meta = out.with_suffix(".json")
    if not path.exists():  # packaged app: converted weights only (bundled, or downloaded by the app)
        from .paths import cached

        hit = cached("encoders", path.stem)
        if hit is not None and hit.with_suffix(".json").exists():
            return mx.load(str(hit)), json.loads(hit.with_suffix(".json").read_text())["keep_layers"]
    st = path.stat()
    if out.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m.get("src_size") == st.st_size and m.get("src_mtime") == int(st.st_mtime):
            return mx.load(str(out)), m["keep_layers"]
    import torch

    ck = torch.load(str(path), map_location="cpu")
    sd = ck.get("pruned_frontend") or ck.get("state_dict")
    keep = list(ck.get("pruned_keep_layers") or ck.get("keep_layers"))
    w = {k: mx.array(v.detach().to(torch.float32).numpy()) for k, v in sd.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), w)
    meta.write_text(json.dumps({"source": path.name, "src_size": st.st_size, "src_mtime": int(st.st_mtime),
                                "keep_layers": keep}))
    return w, keep


class AudioFrontend:
    """Frozen ears shared by every Rush adapter: wav16k -> [T_6.25Hz, 1792] features."""

    def __init__(self, dtype=mx.float16, pruned_ckpt: Optional["Path"] = None) -> None:
        """pruned_ckpt: a Rush checkpoint carrying `pruned_frontend` (e.g. Edge-v2.3's 6-layer encoder) or a
        standalone pruned encoder file with `state_dict`; None = the full 18-layer frozen Qwen3-ASR encoder."""
        cfg = json.loads((AUDIO_PKG / "config.json").read_text(encoding="utf-8"))
        cfg = dict(cfg.get("audio_config", cfg))
        self.name = "Qwen3-ASR encoder"
        if pruned_ckpt is not None:
            w, keep = _load_pruned(pruned_ckpt)
            cfg["encoder_layers"] = len(keep)
            self.name = f"Qwen3-ASR encoder pruned to {len(keep)} layers {keep}"
        else:
            w = mx.load(str(AUDIO_PKG / "audio_tower.safetensors"))
        self.cfg = cfg
        self.dtype = dtype
        self.model = Qwen3ASREncoderMLX(cfg)
        items = []
        for k, v in w.items():
            k = k[len("audio_tower."):] if k.startswith("audio_tower.") else k
            if k.startswith("conv2d") and k.endswith(".weight"):
                v = v.transpose(0, 2, 3, 1)  # torch [O, I, kh, kw] -> mlx [O, kh, kw, I]
            items.append((k, v))
        self.model.load_weights(items, strict=True)
        self.model.set_dtype(dtype)
        mx.eval(self.model.parameters())
        self.n_params = sum(v.size for _, v in items)

    def encode_wav(self, wav: np.ndarray, n_ticks: Optional[int] = None) -> mx.array:
        """wav float32 [S] (S = n_ticks * 2560 when n_ticks given) -> [T, 1792] in self.dtype.

        Matches Qwen3ASR625HzFrontend.forward(active_lengths=[n_ticks]) for a single clip.
        """
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if n_ticks is None:
            n_ticks = int(math.ceil(len(wav) / TICK_SAMPLES))
        mel = log_mel(wav)  # [128, S // 160]
        n_valid = min(mel.shape[1], max(16, n_ticks * 16))
        t_pad = int(math.ceil(mel.shape[1] / CHUNK)) * CHUNK
        if t_pad > mel.shape[1]:
            mel = np.pad(mel, ((0, 0), (0, t_pad - mel.shape[1])))
        # frames beyond n_valid are masked out in the reference (dropped before the transformer)
        h = self.model(mx.array(mel).astype(self.dtype), n_valid)
        if h.shape[0] % 2:
            h = mx.concatenate([h, mx.zeros((1, h.shape[1]), dtype=h.dtype)], axis=0)
        return h.reshape(h.shape[0] // 2, -1)

    def encode_dual(self, mic: np.ndarray, tts_ref: Optional[np.ndarray], n_ticks: int) -> mx.array:
        """[mic; tts_ref] -> h_cat [T, 3584]. Silent/absent reference -> zeros (as in training)."""
        h_mic = self.encode_wav(mic, n_ticks)
        if tts_ref is not None and float(np.max(np.abs(tts_ref))) > 1e-6:
            h_tts = self.encode_wav(tts_ref, n_ticks)
            t = min(h_mic.shape[0], h_tts.shape[0])
            if t < h_mic.shape[0]:
                h_tts = mx.concatenate([h_tts[:t], mx.zeros((h_mic.shape[0] - t, h_tts.shape[1]), h_tts.dtype)], 0)
            else:
                h_tts = h_tts[: h_mic.shape[0]]
        else:
            h_tts = mx.zeros_like(h_mic)
        return mx.concatenate([h_mic, h_tts], axis=-1)
