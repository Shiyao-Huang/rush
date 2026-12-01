"""Streaming audio utilities: stateful resampler, absolute-index ring buffer, voice/energy VADs."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt


class StreamResampler:
    """Chunked polyphase resampling without edge artifacts (fixed look-ahead of `pad` input samples)."""

    def __init__(self, in_rate: int, out_rate: int, pad_out: int = 32) -> None:
        g = math.gcd(in_rate, out_rate)
        self.up, self.down = out_rate // g, in_rate // g
        self.passthrough = self.up == self.down == 1
        self.pad_in = pad_out * self.down  # multiple of `down`
        self.buf = np.zeros(0, dtype=np.float32)  # pending input incl. left context
        self.ctx = 0  # how many leading samples of buf are already-consumed context

    def push(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.passthrough:
            return x
        self.buf = np.concatenate([self.buf, x])
        usable = len(self.buf) - self.ctx - self.pad_in  # samples we can finalize (keep right look-ahead)
        usable -= usable % self.down
        if usable <= 0:
            return np.zeros(0, dtype=np.float32)
        lo = self.ctx - min(self.ctx, self.pad_in)
        seg = self.buf[lo: self.ctx + usable + self.pad_in]
        y = resample_poly(seg, self.up, self.down).astype(np.float32)
        a = (self.ctx - lo) * self.up // self.down
        out = y[a: a + usable * self.up // self.down]
        keep_from = max(0, self.ctx + usable - self.pad_in)
        self.buf = self.buf[keep_from:]
        self.ctx = self.ctx + usable - keep_from
        return out


class AudioRing:
    """Fixed-capacity buffer addressed by absolute sample index (older samples read back as zeros)."""

    def __init__(self, capacity: int) -> None:
        self.cap = int(capacity)
        self.data = np.zeros(self.cap, dtype=np.float32)
        self.hi = 0  # one past the highest absolute index ever written

    def write(self, start: int, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        if n == 0:
            return
        if n > self.cap:
            x, start, n = x[-self.cap:], start + n - self.cap, self.cap
        if start + n > self.hi:  # clear any gap we skip over (stale wrapped data)
            gap_lo = max(self.hi, start + n - self.cap)
            if gap_lo < start:
                self._put(gap_lo, np.zeros(start - gap_lo, dtype=np.float32))
            self.hi = start + n
        self._put(start, x)

    def _put(self, start: int, x: np.ndarray) -> None:
        i = start % self.cap
        n = len(x)
        first = min(n, self.cap - i)
        self.data[i: i + first] = x[:first]
        if first < n:
            self.data[: n - first] = x[first:]

    def read(self, start: int, end: int) -> np.ndarray:
        n = max(0, end - start)
        out = np.zeros(n, dtype=np.float32)
        lo, hi = max(start, self.hi - self.cap), min(end, self.hi)
        if hi > lo:
            i, m = lo % self.cap, hi - lo
            first = min(m, self.cap - i)
            out[lo - start: lo - start + first] = self.data[i: i + first]
            if first < m:
                out[lo - start + first: hi - start] = self.data[: m - first]
        return out


def frame_db(x: np.ndarray, frame: int) -> np.ndarray:
    f = np.asarray(x, dtype=np.float64)[: len(x) // frame * frame].reshape(-1, frame)
    return 10.0 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)


class EnergyVAD:
    """20 ms frame energy VAD with an adaptive noise floor: acoustic presence only ("someone is talking").

    It deliberately does not try to tell echo from the user — the session decides that with waveform
    coherence against the known playback (echo_coherence) — and turn semantics come from the Rush turn
    adapter. (An energy double-talk detector with online coupling learning was tried first and dropped: it
    learned the user's own voice as "echo" during interruptions and stopped hearing them.)"""

    def __init__(self, sr: int = 16000, frame_ms: int = 20, margin_db: float = 14.0, abs_min_db: float = -38.0,
                 speaking_margin_db: float = 18.0, min_frames: int = 5) -> None:
        self.frame = sr * frame_ms // 1000
        self.margin_db = margin_db
        self.speaking_margin_db = speaking_margin_db
        self.abs_min_db = abs_min_db
        self.min_frames = min_frames
        self.floor_db = -52.0
        self._init = 0

    def process(self, x: np.ndarray, ai_speaking: bool = False) -> tuple:
        db = frame_db(x, self.frame)
        margin = self.speaking_margin_db if ai_speaking else self.margin_db
        thr = max(self.floor_db + margin, self.abs_min_db)
        active = db > thr
        n_active = int(active.sum())
        # floor: steady tracking of ambient noise; never learn from echo
        for d in (db if not ai_speaking else []):  # never learn the noise floor from echo
            if self._init < 10:
                self.floor_db = d if self._init == 0 else (0.7 * self.floor_db + 0.3 * d)
                self._init += 1
            elif d < self.floor_db:
                self.floor_db = 0.85 * self.floor_db + 0.15 * d
            elif d < self.floor_db + margin:
                self.floor_db += 0.05 * (d - self.floor_db)
        self.floor_db = float(min(max(self.floor_db, -70.0), -32.0))
        level = 10.0 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)
        return float(level), n_active >= self.min_frames, n_active


class VoiceVAD:
    """Speech presence per 160 ms tick = energy over an adaptive noise floor AND voicing (pitch periodicity).

    Energy alone fires on keyboard clicks, desk knocks, breath, mouse clicks and chair noise (2026-11-30: a live
    session never left "user speaking", so every turn end was "resumed" and every reply cancelled). Voiced speech
    is periodic at the vocal-fold rate; those noises are not. Per 20 ms frame: band-pass 80-1000 Hz (stateful),
    decimate to 4 kHz, normalized autocorrelation over F0 70-400 Hz on a 40 ms window; voiced = NCCF >= `voicing`.
      onset (listening)          >= 2 voiced + >= 3 active frames   (~40 ms of voicing inside 160 ms)
      continuation (in a turn)   >= 1 voiced + >= 2 active frames   (fricatives between vowels keep a turn alive)
      while Rush is audible      margin + 3 dB, onset rule          (echo is voiced too: the session's waveform
                                                                     coherence check tells it from the user)
    `margin_db` (session.rush.vad.threshold_db) = how far above the room's noise floor a frame must be."""

    SR, DEC = 16000, 4
    SUSTAIN_DB = 4.0

    def __init__(self, margin_db: float = 14.0, abs_min_db: float = -50.0, voicing: float = 0.55,
                 frame_ms: int = 20) -> None:
        self.margin_db = float(margin_db)
        self.abs_min_db = abs_min_db
        self.voicing = voicing
        self.frame = self.SR * frame_ms // 1000
        self.floor_db = -60.0
        self._init = 0
        self._sos = butter(4, [80, 1000], btype="bandpass", fs=self.SR, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2))
        self._tail = np.zeros(self.frame // self.DEC, dtype=np.float64)  # previous 20 ms at 4 kHz (window context)
        fs = self.SR // self.DEC
        self._lags = np.arange(int(fs / 400), int(fs / 70) + 1)

    def _nccf(self, y4: np.ndarray, n_frames: int) -> np.ndarray:
        f4 = self.frame // self.DEC
        x = np.concatenate([self._tail, y4])
        self._tail = y4[-f4:].copy()
        out = np.zeros(n_frames)
        lag = np.zeros(n_frames)
        for i in range(n_frames):
            w = x[i * f4: i * f4 + 2 * f4]
            w = w - w.mean()
            n = len(w)
            best, best_tau = 0.0, 0
            e = np.cumsum(np.concatenate([[0.0], w * w]))
            for tau in self._lags:
                if tau >= n - 8:
                    break
                num = float(np.dot(w[: n - tau], w[tau:]))
                den = (e[n - tau] - e[0]) * (e[n] - e[tau])
                if den > 1e-12 and num > 0:
                    r = num / np.sqrt(den)
                    if r > best:
                        best, best_tau = r, tau
            out[i], lag[i] = best, best_tau
        return out, lag

    def process(self, x: np.ndarray, ai_speaking: bool = False, in_turn: bool = False) -> tuple:
        x = np.asarray(x, dtype=np.float64)
        db = frame_db(x, self.frame)
        margin = self.margin_db + (3.0 if ai_speaking else 0.0)
        thr = max(self.floor_db + margin, self.abs_min_db)
        active = db > thr
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        voiced = np.zeros_like(active)
        lag = np.zeros(len(db))
        if active.any():
            v, lag = self._nccf(y[:: self.DEC], len(db))
            voiced = active & (v >= self.voicing)
        else:
            self._tail = y[:: self.DEC][-(self.frame // self.DEC):].copy()
        n_act, n_voi = int(active.sum()), int(voiced.sum())
        # sustained voicing: a vowel holds its level AND its pitch for >= 2 frames; a knock rings but decays fast,
        # and key thocks during typing each ring at their own frequency (pitch jumps between frames)
        steady_pitch = np.abs(np.diff(lag)) <= np.maximum(2.0, 0.15 * lag[:-1])
        sus = bool(np.any(voiced[1:] & voiced[:-1] & (np.abs(np.diff(db)) <= self.SUSTAIN_DB) & steady_pitch))
        if in_turn and not ai_speaking:
            speech = n_voi >= 1 and n_act >= 2
        else:
            speech = sus and n_voi >= 2 and n_act >= 3
        # noise floor: fast to fall, slow to rise; learns only from frames that look like background, never echo
        for d, a in zip(db if not ai_speaking else [], active):
            if self._init < 10:
                self.floor_db = d if self._init == 0 else min(self.floor_db, d)
                self._init += 1
            elif d < self.floor_db:
                self.floor_db = 0.7 * self.floor_db + 0.3 * d
            elif not a:
                self.floor_db += 0.004 * (d - self.floor_db)
        self.floor_db = float(min(max(self.floor_db, -90.0), -30.0))
        level = 10.0 * np.log10(np.mean(x ** 2) + 1e-12)
        return float(level), bool(speech), n_act, n_voi


def echo_coherence(mic: np.ndarray, ref: np.ndarray, max_lag: int) -> float:
    """Max normalized cross-correlation of `mic` against `ref` delayed by 0..max_lag samples.

    `ref` must cover [mic_start - max_lag, mic_end). Echo (a delayed, scaled copy of the playback) scores
    high; user speech over echo scores low because it is uncorrelated with what Rush played."""
    m = np.asarray(mic, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    n = len(m)
    if n == 0 or len(r) < n + max_lag:
        return 0.0
    m = m - m.mean()
    em = float(np.sum(m * m))
    if em < 1e-10:
        return 0.0
    size = 1 << int(np.ceil(np.log2(n + len(r))))
    xc = np.fft.irfft(np.fft.rfft(r, size) * np.conj(np.fft.rfft(m, size)), size)
    # xc[j] = sum_i m[i] * r[i + j]; mic sample i aligns with ref sample (max_lag + i) at zero delay
    lags = np.arange(0, max_lag + 1)
    j = max_lag - lags
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    er = c2[j + n] - c2[j]
    ncc = np.abs(xc[j]) / np.sqrt(em * np.maximum(er, 1e-10))
    return float(np.max(ncc))


def rms_db(x: Optional[np.ndarray]) -> float:
    if x is None or len(x) == 0:
        return -120.0
    return float(10.0 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))
