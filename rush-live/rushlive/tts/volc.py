"""Volcengine Doubao TTS (cloud) for Rush Live: streaming HTTP /api/v3/tts/unidirectional.

Same auth/endpoint as jev/bench/pregen_volc_wavs.py. The key is read at runtime from $VOLC_API_KEY or the KEY=VALUE
file named by $RUSH_VOLC_ENV (dev: set in the gitignored .env.local; the Mac app passes the key from the Keychain);
it is never stored in this repo or printed.
Replies are sent to Volcengine for synthesis (the user asked for this voice); the on-device voice remains the
fallback whenever the key is missing or a request fails.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

HOST = "openspeech.bytedance.com"
PATH = "/api/v3/tts/unidirectional"
RESOURCE = "volc.service_type.10029"  # Doubao TTS (bigtts voices)
DEFAULT_ENV = ""  # no machine-specific default: set VOLC_API_KEY, or RUSH_VOLC_ENV=<path to a KEY=VALUE file>
VOICES = [  # bilingual (zh/en) Doubao voices; the first is the default used by the user's other projects
    {"id": "volc:zh_female_shuangkuaisisi_moon_bigtts", "name": "爽快思思 (Doubao)", "language": "zh-CN", "quality": "cloud"},
    {"id": "volc:zh_male_wennuanahu_moon_bigtts", "name": "温暖阿虎 (Doubao)", "language": "zh-CN", "quality": "cloud"},
    {"id": "volc:zh_female_tianmeixiaoyuan_moon_bigtts", "name": "甜美小源 (Doubao)", "language": "zh-CN", "quality": "cloud"},
]


def _load_key() -> str:
    key = os.environ.get("VOLC_API_KEY", "").strip()
    if key:
        return key
    env_file = os.environ.get("RUSH_VOLC_ENV", DEFAULT_ENV)
    p = Path(env_file) if env_file else None
    if p is not None and p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("VOLC_API_KEY") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


class VolcTTS:
    def __init__(self, out_rate: int = 24000) -> None:
        self.out_rate = out_rate
        self.key = _load_key()
        self._pool: "queue.Queue[http.client.HTTPSConnection]" = queue.Queue()
        self.voices: List[dict] = list(VOICES) if self.key else []
        self.last_ttfb_ms: Optional[float] = None
        self.transport = "http"
        self.ws_errors = 0
        self.ws = None
        # Opt-in: the warm WS pool saved only ~40 ms median TTFB (399 vs 440 ms) but pooled sockets the server had
        # silently closed stalled a reply 4.8 s and 19 s before the HTTP fallback (cases_20261130-1239, 0.8B).
        if self.key and os.environ.get("RUSH_VOLC_WS", "0") == "1":
            from .volc_ws import VolcBidiTTS

            self.ws = VolcBidiTTS(self.key, resource=RESOURCE, pool=2)

    @property
    def available(self) -> bool:
        return bool(self.key)

    def _conn(self) -> http.client.HTTPSConnection:
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            c = http.client.HTTPSConnection(HOST, timeout=15)
            c.connect()
            return c

    def warmup(self) -> None:
        """Opens two keep-alive connections (TLS ~0.2 s each) and checks the key with a 1-word request."""
        if not self.available:
            return
        conns = [self._conn() for _ in range(2)]
        for c in conns:
            self._pool.put(c)
        if self.ws is not None:
            self.ws.prewarm()  # two StartConnection'ed sockets, refreshed before the server's idle timeout
        for _ in self.stream("好。", VOICES[0]["id"]):
            pass

    def stream(self, text: str, voice_id: Optional[str], cancel: Optional[threading.Event] = None,
               rate_hz: Optional[int] = None) -> Iterator[np.ndarray]:
        """HTTP streaming (default). With RUSH_VOLC_WS=1: warm bidirectional WebSocket first, HTTP if it fails
        before any audio. Raises if both fail."""
        speaker = (voice_id or VOICES[0]["id"]).split("volc:", 1)[-1]
        if self.ws is not None:
            sent = False
            try:
                for chunk in self.ws.stream(text, speaker, rate_hz=int(rate_hz or self.out_rate), cancel=cancel):
                    sent = True
                    yield chunk
                self.last_ttfb_ms, self.transport = self.ws.last_ttfb_ms, "ws"
                return
            except Exception:
                self.ws_errors += 1
                if sent:
                    return
        self.transport = "http"
        yield from self._stream_http(text, voice_id, cancel, rate_hz)

    def _stream_http(self, text: str, voice_id: Optional[str], cancel: Optional[threading.Event] = None,
                     rate_hz: Optional[int] = None) -> Iterator[np.ndarray]:
        """Yields int16 PCM chunks as Volcengine streams them. Raises on HTTP / API errors."""
        speaker = (voice_id or VOICES[0]["id"]).split("volc:", 1)[-1]
        body = json.dumps({"user": {"uid": "rush-live"},
                           "req_params": {"text": text, "speaker": speaker,
                                          "audio_params": {"format": "pcm", "sample_rate": int(rate_hz or self.out_rate)}}},
                          ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Api-Key": self.key, "X-Api-Resource-Id": RESOURCE,
                   "X-Api-Request-Id": str(uuid.uuid4())}
        for attempt in range(2):  # a pooled connection may have been closed by the server: retry once fresh
            conn = self._conn()
            t0 = time.perf_counter()
            try:
                conn.request("POST", PATH, body=body, headers=headers)
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"volc http {resp.status}: {resp.read()[:200]!r}")
                first = True
                carry = b""
                while True:
                    if cancel is not None and cancel.is_set():
                        conn.close()  # abandon the rest of this response
                        return
                    line = resp.readline()
                    if not line:
                        break
                    t = line.decode("utf-8", "replace").strip()
                    if t.startswith("data:"):
                        t = t[5:].strip()
                    if not t or t == "[DONE]":
                        continue
                    try:
                        obj = json.loads(t)
                    except ValueError:
                        continue
                    code = obj.get("code")
                    if code not in (None, 0, 20000000) and str(obj.get("message", "")).lower() not in ("ok", "success"):
                        raise RuntimeError(f"volc api code={code} msg={obj.get('message')}")
                    if obj.get("data"):
                        raw = carry + base64.b64decode(obj["data"])
                        n = len(raw) // 2 * 2
                        carry = raw[n:]
                        if first:
                            self.last_ttfb_ms = (time.perf_counter() - t0) * 1000.0
                            first = False
                        if n:
                            yield np.frombuffer(raw[:n], dtype="<i2").copy()
                self._pool.put(conn)
                return
            except (http.client.HTTPException, ConnectionError, OSError) as exc:
                conn.close()
                if attempt == 1:
                    raise RuntimeError(f"volc connection failed: {exc!r}")
