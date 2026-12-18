"""Volcengine Doubao TTS (cloud) for Rush Live: streaming HTTP /api/v3/tts/unidirectional.

Same auth/endpoint as jev/bench/pregen_volc_wavs.py. The key is read at runtime from $VOLC_API_KEY or the KEY=VALUE
file named by $RUSH_VOLC_ENV (dev: set in the gitignored .env.local; the Mac app passes the key from the Keychain);
it is never stored in this repo or printed.
Replies are sent to Volcengine for synthesis (the user asked for this voice); the on-device voice remains the
fallback whenever the key is missing or a request fails.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

log = logging.getLogger(__name__)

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


def make_cache_key(
    text: str,
    voice: str,
    sample_rate: int,
    speed: float = 1.0,
    fmt: str = "pcm_s16le",
    provider: str = "volc",
    resource: str = RESOURCE,
    speech_rate: float = 0.0,
) -> str:
    raw = f"{provider}|{resource}|{voice}|{int(sample_rate)}|{speed}|{speech_rate}|{fmt}|{text.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class VolcTTSCache:
    """Thread-safe 2-level (memory + atomic disk LRU) cache for synthesized Volcengine PCM audio."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        max_bytes: Optional[int] = None,
        mem_max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        default_dir = Path.home() / ".cache" / "rush-live" / "volc_tts_cache"
        env_dir = os.environ.get("RUSH_VOLC_TTS_CACHE_DIR", "").strip()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (Path(env_dir) if env_dir else default_dir)
        env_max = os.environ.get("RUSH_VOLC_TTS_CACHE_MAX_BYTES", "").strip()
        self.max_bytes = int(max_bytes) if max_bytes is not None else (int(env_max) if env_max else 200 * 1024 * 1024)
        self.mem_max_bytes = min(int(mem_max_bytes), max(1, self.max_bytes))
        self._lock = threading.Lock()
        self._mem: "OrderedDict[str, bytes]" = OrderedDict()
        self._mem_bytes = 0
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _mem_put(self, key: str, data: bytes) -> None:
        if len(data) > self.mem_max_bytes:
            return
        if key in self._mem:
            self._mem_bytes -= len(self._mem.pop(key))
        self._mem[key] = data
        self._mem_bytes += len(data)
        while self._mem_bytes > self.mem_max_bytes and self._mem:
            _, evicted = self._mem.popitem(last=False)
            self._mem_bytes -= len(evicted)

    def get(self, key: str) -> Tuple[Optional[bytes], str]:
        with self._lock:
            data = self._mem.get(key)
            if data is not None:
                self._mem.move_to_end(key)
                return data, "mem"
        path = self.cache_dir / f"{key}.pcm"
        if not path.is_file():
            return None, "miss"
        try:
            data = path.read_bytes()
            os.utime(path, None)
        except OSError:
            return None, "miss"
        with self._lock:
            self._mem_put(key, data)
        return data, "disk"

    def put(self, key: str, data: bytes) -> None:
        if not data or len(data) > self.max_bytes:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.cache_dir / f"{key}.pcm"
        tmp_path = self.cache_dir / f".{key}.{uuid.uuid4().hex}.tmp"
        try:
            tmp_path.write_bytes(data)
            os.replace(tmp_path, final_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        with self._lock:
            self._mem_put(key, data)
            self._evict_disk_locked()

    def _evict_disk_locked(self) -> None:
        entries: List[Tuple[float, int, Path]] = []
        total = 0
        try:
            for p in self.cache_dir.iterdir():
                if p.suffix != ".pcm" or not p.is_file():
                    continue
                st = p.stat()
                total += st.st_size
                entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            return
        if total <= self.max_bytes:
            return
        entries.sort(key=lambda item: item[0])  # oldest mtime first
        for _, sz, p in entries:
            if total <= self.max_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total -= sz
            except OSError:
                pass


class VolcTTS:
    def __init__(self, out_rate: int = 24000, cache: Optional[VolcTTSCache] = None) -> None:
        self.out_rate = out_rate
        self.key = _load_key()
        self._pool: "queue.Queue[http.client.HTTPSConnection]" = queue.Queue()
        self.voices: List[dict] = list(VOICES) if self.key else []
        self.last_ttfb_ms: Optional[float] = None
        self.transport = "http"
        self.ws_errors = 0
        self.ws = None
        self._last_http_completed = False
        self.cache = cache if cache is not None else VolcTTSCache()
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
            proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
            if proxy:
                parsed = urlparse(proxy if "://" in proxy else f"http://{proxy}")
                if parsed.hostname:
                    c = http.client.HTTPSConnection(parsed.hostname, parsed.port or 8080, timeout=15)
                    c.set_tunnel(HOST, 443)
                    c.connect()
                    return c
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
        """HTTP streaming (default) with 2-level LRU persistent cache. With RUSH_VOLC_WS=1: warm bidirectional
        WebSocket first, HTTP if it fails before any audio. Raises if both fail."""
        cleaned = (text or "").strip()
        if not cleaned:
            return
        sr = int(rate_hz or self.out_rate)
        speaker = (voice_id or VOICES[0]["id"]).split("volc:", 1)[-1]
        use_cache = os.environ.get("RUSH_VOLC_TTS_CACHE", "1") != "0"
        cache_key = make_cache_key(
            cleaned,
            speaker,
            sr,
            speed=1.0,
            fmt="pcm_s16le",
            provider="volc",
            resource=RESOURCE,
            speech_rate=0.0,
        )
        t0 = time.perf_counter()

        if use_cache:
            cached, layer = self.cache.get(cache_key)
            if cached is not None:
                if len(cached) == 0 or (len(cached) % 2) != 0:
                    log.warning("volc_tts cache=CORRUPT layer=%s key=%s bytes=%d -> fallback miss", layer, cache_key[:12], len(cached))
                else:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_ttfb_ms = dt_ms
                    self.transport = f"cache:{layer}"
                    log.info("volc_tts cache=HIT layer=%s key=%s bytes=%d elapsed_ms=%.2f", layer, cache_key[:12], len(cached), dt_ms)
                    yield np.frombuffer(cached, dtype="<i2").copy()
                    return

        chunks: List[np.ndarray] = []
        if self.ws is not None:
            sent = False
            try:
                for chunk in self.ws.stream(cleaned, speaker, rate_hz=sr, cancel=cancel):
                    sent = True
                    chunks.append(chunk)
                    yield chunk
                self.last_ttfb_ms, self.transport = self.ws.last_ttfb_ms, "ws"
                if use_cache and chunks and not (cancel is not None and cancel.is_set()):
                    pcm_bytes = b"".join(c.astype("<i2", copy=False).tobytes() for c in chunks)
                    self.cache.put(cache_key, pcm_bytes)
                    log.info("volc_tts cache=MISS transport=ws key=%s bytes=%d elapsed_ms=%.2f", cache_key[:12], len(pcm_bytes), (time.perf_counter() - t0) * 1000.0)
                return
            except Exception:
                self.ws_errors += 1
                if sent:
                    return
        self.transport = "http"
        self._last_http_completed = False
        for chunk in self._stream_http(cleaned, voice_id, cancel, rate_hz):
            chunks.append(chunk)
            yield chunk
        if use_cache and self._last_http_completed and chunks and not (cancel is not None and cancel.is_set()):
            pcm_bytes = b"".join(c.astype("<i2", copy=False).tobytes() for c in chunks)
            self.cache.put(cache_key, pcm_bytes)
            log.info("volc_tts cache=MISS transport=http key=%s bytes=%d elapsed_ms=%.2f", cache_key[:12], len(pcm_bytes), (time.perf_counter() - t0) * 1000.0)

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
                    if not t:
                        continue
                    if t == "[DONE]":
                        self._last_http_completed = True
                        continue
                    try:
                        obj = json.loads(t)
                    except ValueError:
                        continue
                    code = obj.get("code")
                    if code == 20000000:
                        self._last_http_completed = True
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
