"""Qwen3-TTS 1.7B (Sophon-Realtime Apache-2.0 Talker + Multi-Voice presets) client for Rush Live.

Talks to a Qwen3-TTS HTTP streaming server (configured via $RUSH_QWEN3_TTS_URL, e.g. http://127.0.0.1:18620
over an SSH tunnel to a GPU host or a local server). Voices include the four Apache-2.0 Sophon presets
(`chelsie_zh`, `chelsie_en`, `brand_zh`, `brand_en`) plus any zero-shot cloned voice (`qwen3:<name>`)
placed in the server's `voices/` directory.

If $RUSH_QWEN3_TTS_URL is unset or the server fails before audio starts, TTSHub falls back cleanly to
the on-device Swift AVSpeechSynthesizer voice.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from typing import Iterator, List, Optional
from urllib.parse import urlparse

import numpy as np
from scipy.signal import resample_poly

VOICES: List[dict] = [
    {"id": "qwen3:chelsie_zh", "name": "Chelsie 中文 (Qwen3-TTS)", "language": "zh-CN", "quality": "neural"},
    {"id": "qwen3:chelsie_en", "name": "Chelsie English (Qwen3-TTS)", "language": "en-US", "quality": "neural"},
    {"id": "qwen3:brand_zh", "name": "Brand 中文 (Qwen3-TTS)", "language": "zh-CN", "quality": "neural"},
    {"id": "qwen3:brand_en", "name": "Brand English (Qwen3-TTS)", "language": "en-US", "quality": "neural"},
]


def _default_url() -> str:
    url = os.environ.get("RUSH_QWEN3_TTS_URL", "").strip().rstrip("/")
    if url:
        return url
    # Auto-detect local MLX Qwen3-TTS + HiddenBridge v2 server on 127.0.0.1:18620
    try:
        conn = http.client.HTTPConnection("127.0.0.1", 18620, timeout=0.35)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        if resp.status == 200 and json.loads(body.decode("utf-8")).get("ok"):
            return "http://127.0.0.1:18620"
    except Exception:
        pass
    return ""


class Qwen3TTS:
    """Streaming HTTP client for Qwen3-TTS 1.7B Talker (24 kHz int16 PCM)."""

    def __init__(self, out_rate: int = 24000, base_url: Optional[str] = None, timeout: float = 30.0) -> None:
        self.out_rate = int(out_rate)
        self.base_url = (base_url if base_url is not None else _default_url()).strip().rstrip("/")
        self.timeout = float(timeout)
        self.voices: List[dict] = list(VOICES) if self.base_url else []
        self.last_ttfb_ms: Optional[float] = None
        self.last_rtf: Optional[float] = None
        self.errors = 0

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def _connect(self) -> tuple[http.client.HTTPConnection, str]:
        u = urlparse(self.base_url)
        if not u.hostname:
            raise ValueError(f"invalid RUSH_QWEN3_TTS_URL: {self.base_url!r}")
        if u.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=self.timeout)
        else:
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=self.timeout)
        prefix = (u.path or "").rstrip("/")
        return conn, prefix

    def pick_voice(self, lang: str, requested: Optional[str] = None) -> Optional[dict]:
        if not self.available:
            return None
        if requested and requested.startswith("qwen3:"):
            for v in self.voices:
                if v["id"] == requested:
                    return v
            # Allow zero-shot cloned voices hosted on the server (voices/<name>.pt|.wav|.flac)
            name = requested.split("qwen3:", 1)[1].strip()
            if name:
                return {
                    "id": f"qwen3:{name}",
                    "name": f"{name} (Qwen3-TTS)",
                    "language": "zh-CN" if lang == "zh" else "en-US",
                    "quality": "neural",
                }
        target_id = "qwen3:chelsie_zh" if lang == "zh" else "qwen3:chelsie_en"
        return next((v for v in self.voices if v["id"] == target_id), self.voices[0])

    def health(self) -> dict:
        conn, prefix = self._connect()
        try:
            conn.request("GET", f"{prefix}/health")
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"qwen3_tts health http {resp.status}: {raw[:200]!r}")
            return json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def warmup(self) -> None:
        if not self.available:
            return
        self.health()
        for _ in self.stream("你好。", "qwen3:chelsie_zh", lang="zh"):
            pass

    def stream(
        self,
        text: str,
        voice_id: Optional[str] = None,
        cancel: Optional[threading.Event] = None,
        rate_hz: Optional[int] = None,
        lang: Optional[str] = None,
        speed: float = 1.0,
        hidden_states_b64: str = "",
        hidden_shape: Optional[List[int]] = None,
    ) -> Iterator[np.ndarray]:
        """Stream int16 PCM chunks from POST /v1/tts/stream. Raises on network/HTTP errors."""
        if not self.available:
            raise RuntimeError("Qwen3TTS is not configured (set RUSH_QWEN3_TTS_URL)")
        out_rate = int(rate_hz or self.out_rate)
        speaker = (voice_id or ("qwen3:chelsie_zh" if (lang or "zh") == "zh" else "qwen3:chelsie_en"))
        if speaker.startswith("qwen3:"):
            speaker = speaker.split("qwen3:", 1)[1]
        if lang is None:
            lang = "en" if speaker.endswith("_en") else "zh"

        req_obj: Dict[str, object] = {"text": text, "voice": speaker, "language": lang, "sample_rate": out_rate, "speed": float(speed)}
        if hidden_states_b64 and hidden_shape:
            req_obj["hidden_states_b64"] = hidden_states_b64
            req_obj["hidden_shape"] = hidden_shape
        body = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/octet-stream"}

        conn, prefix = self._connect()
        t0 = time.perf_counter()
        total_samples = 0
        try:
            conn.request("POST", f"{prefix}/v1/tts/stream", body=body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read()[:300]
                raise RuntimeError(f"qwen3_tts http {resp.status}: {err_body!r}")
            src_rate = int(resp.getheader("X-Sample-Rate") or "24000")
            first = True
            carry = b""
            while True:
                if cancel is not None and cancel.is_set():
                    return
                raw = resp.read(2048)
                if not raw:
                    break
                buf = carry + raw
                n = (len(buf) // 2) * 2
                carry = buf[n:]
                if not n:
                    continue
                pcm = np.frombuffer(buf[:n], dtype="<i2").copy()
                if src_rate != out_rate and len(pcm):
                    f32 = pcm.astype(np.float32) / 32768.0
                    g = int(np.gcd(src_rate, out_rate))
                    f32 = resample_poly(f32, out_rate // g, src_rate // g)
                    pcm = np.clip(f32 * 32768.0, -32768, 32767).astype(np.int16)
                if first:
                    self.last_ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    first = False
                total_samples += len(pcm)
                yield pcm
            if total_samples > 0:
                elapsed = time.perf_counter() - t0
                dur = total_samples / float(out_rate)
                self.last_rtf = elapsed / max(dur, 1e-6)
        finally:
            conn.close()
