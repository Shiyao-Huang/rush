"""Whisper 128-bin log-mel, numerically matching Qwen3ASR625HzFrontend._gpu_whisper_log_mel.

Reference (native-duplex-pretrain/models/dualffn_duplex_pretrain.py): torch.stft(n_fft=400, hop=160,
hann(400, periodic), center=True, reflect pad) -> |X|^2 with the last frame dropped -> mel (slaney,
128 bins) -> log10(clamp 1e-10) -> max(x, global_max - 8) -> (x + 4) / 4.
"""
from __future__ import annotations

import numpy as np

from .paths import AUDIO_PKG, CACHE_DIR

N_FFT = 400
HOP = 160
_FILTERS = None
_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # periodic Hann


def mel_filters() -> np.ndarray:
    """[201, 128] slaney mel filterbank identical to WhisperFeatureExtractor(audio_pkg).mel_filters."""
    global _FILTERS
    if _FILTERS is not None:
        return _FILTERS
    cache = CACHE_DIR / "whisper_mel_filters_201x128.npy"
    if cache.exists():
        _FILTERS = np.load(cache)
        return _FILTERS
    from transformers import WhisperFeatureExtractor  # one-time, cached afterwards

    fb = np.asarray(WhisperFeatureExtractor.from_pretrained(str(AUDIO_PKG)).mel_filters, dtype=np.float32)
    if fb.shape[0] != N_FFT // 2 + 1:
        fb = fb.T
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, fb)
    _FILTERS = fb
    return fb


def log_mel(wav: np.ndarray) -> np.ndarray:
    """wav: float32 [S] at 16 kHz -> float32 [128, S // 160]."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)[:-1]  # drop last frame like stft[..., :-1]
    mel = power @ mel_filters()
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).T.astype(np.float32)
