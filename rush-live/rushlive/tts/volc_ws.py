"""Volcengine Doubao TTS over the V3 bidirectional WebSocket (wss://openspeech.bytedance.com/api/v3/tts/bidirection).

Why: the HTTP path pays TLS + request setup per sentence. Here a small pool of connections is opened and
StartConnection'ed ahead of time; each sentence is one session (StartSession -> TaskRequest -> FinishSession) on a
warm connection, and PCM arrives as TTSResponse frames. Same key/voices as tts/volc.py (key read at runtime only).

V3 binary frame (big-endian): 4-byte header [ver<<4|hdr_words, msg_type<<4|flags, serial<<4|compress, 0], then
event:int32 (flags & 0b0100), then id (session id, or connect id on connection events): u32 len + bytes, then
payload: u32 len + bytes. Error frames (msg_type 0b1111) carry code:int32 + payload.
"""
from __future__ import annotations

import atexit
import json
import struct
import threading
import time
import uuid
from typing import Iterator, List, Optional

import numpy as np

URL = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"

FULL_CLIENT, AUDIO_ONLY_SERVER, FULL_SERVER, ERROR = 0b0001, 0b1011, 0b1001, 0b1111
WITH_EVENT = 0b0100
JSON_SER, RAW_SER = 0b0001, 0b0000
EV = {"StartConnection": 1, "FinishConnection": 2, "ConnectionStarted": 50, "ConnectionFailed": 51,
      "ConnectionFinished": 52, "StartSession": 100, "CancelSession": 101, "FinishSession": 102,
      "SessionStarted": 150, "SessionCanceled": 151, "SessionFinished": 152, "SessionFailed": 153,
      "TaskRequest": 200, "TTSSentenceStart": 350, "TTSSentenceEnd": 351, "TTSResponse": 352}
EV_NAME = {v: k for k, v in EV.items()}
CONNECTION_EVENTS = {EV["ConnectionStarted"], EV["ConnectionFailed"], EV["ConnectionFinished"]}
NO_ID_EVENTS = {EV["StartConnection"], EV["FinishConnection"]}
RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)


def frame(event: int, payload: dict, session_id: Optional[str] = None) -> bytes:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    out = bytes([0x11, (FULL_CLIENT << 4) | WITH_EVENT, (JSON_SER << 4) | 0, 0]) + struct.pack(">i", event)
    if event not in NO_ID_EVENTS:
        sid = (session_id or "").encode("utf-8")
        out += struct.pack(">I", len(sid)) + sid
    return out + struct.pack(">I", len(body)) + body


def parse(data: bytes) -> dict:
    hdr = (data[0] & 0x0F) * 4
    mtype, flags = data[1] >> 4, data[1] & 0x0F
    ser = data[2] >> 4
    p = hdr
    msg: dict = {"type": mtype, "event": None, "id": None, "payload": b"", "code": None}
    if mtype == ERROR:
        msg["code"] = struct.unpack(">i", data[p:p + 4])[0]
        p += 4
    elif flags & WITH_EVENT:
        msg["event"] = struct.unpack(">i", data[p:p + 4])[0]
        p += 4
        if msg["event"] not in NO_ID_EVENTS:
            n = struct.unpack(">I", data[p:p + 4])[0]
            msg["id"] = data[p + 4:p + 4 + n].decode("utf-8", "replace")
            p += 4 + n
    n = struct.unpack(">I", data[p:p + 4])[0]
    payload = data[p + 4:p + 4 + n]
    if ser == JSON_SER and mtype != AUDIO_ONLY_SERVER:
        try:
            payload = json.loads(payload.decode("utf-8")) if payload else {}
        except Exception:
            pass
    msg["payload"] = payload
    return msg


class _Conn:
    """One warm WebSocket connection (StartConnection done). One session at a time."""

    def __init__(self, key: str, resource: str, timeout: float) -> None:
        from websockets.sync.client import connect

        self.ws = connect(URL, additional_headers={"X-Api-Key": key, "X-Api-Resource-Id": resource,
                                                  "X-Api-Connect-Id": str(uuid.uuid4())},
                          max_size=16 * 2 ** 20, open_timeout=timeout, close_timeout=1)
        self.ws.send(frame(EV["StartConnection"], {}))
        m = parse(self.ws.recv(timeout=timeout))
        if m["event"] != EV["ConnectionStarted"]:
            raise RuntimeError(f"volc ws: no ConnectionStarted ({EV_NAME.get(m['event'], m['event'])} {m['code']} {m['payload']})")
        self.born = time.monotonic()

    def close(self) -> None:
        try:
            self.ws.send(frame(EV["FinishConnection"], {}))
            self.ws.close()
        except Exception:
            pass


class VolcBidiTTS:
    """Pool of warm bidirectional connections; `stream()` yields int16 PCM chunks as they arrive."""

    MAX_AGE_S = 50.0  # recycle idle connections before the server times them out

    def __init__(self, key: str, resource: str = "volc.service_type.10029", pool: int = 2, timeout: float = 4.0) -> None:
        self.key, self.resource, self.size, self.timeout = key, resource, pool, timeout
        self._idle: List[_Conn] = []
        self._lock = threading.Lock()
        self.last_ttfb_ms: Optional[float] = None
        self.errors = 0
        atexit.register(self.close_all)  # socket reader threads must not keep a script alive

    def close_all(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for c in idle:
            c.close()

    def _take(self) -> _Conn:
        with self._lock:
            while self._idle:
                c = self._idle.pop()
                if time.monotonic() - c.born < self.MAX_AGE_S:
                    return c
                c.close()
        return _Conn(self.key, self.resource, self.timeout)

    def _give(self, c: _Conn) -> None:
        with self._lock:
            if len(self._idle) < self.size:
                self._idle.append(c)
                return
        c.close()

    def prewarm(self) -> None:
        """Open the pool now so the first reply does not pay TLS + handshake (~150-300 ms)."""
        conns = []
        for _ in range(self.size):
            try:
                conns.append(_Conn(self.key, self.resource, self.timeout))
            except Exception:
                self.errors += 1
                break
        for c in conns:
            self._give(c)
        t = threading.Timer(self.MAX_AGE_S * 0.8, self._refresh)
        t.daemon = True  # never keep the process alive
        t.start()

    def _refresh(self) -> None:
        with self._lock:
            stale = [c for c in self._idle if time.monotonic() - c.born >= self.MAX_AGE_S * 0.75]
            self._idle = [c for c in self._idle if c not in stale]
        for c in stale:
            c.close()
        self.prewarm()

    def stream(self, text: str, speaker: str, rate_hz: int = 24000, cancel: Optional[threading.Event] = None,
               speech_rate: int = 0) -> Iterator[np.ndarray]:
        rate = rate_hz if rate_hz in RATES else 24000
        sid = uuid.uuid4().hex
        params = {"speaker": speaker, "audio_params": {"format": "pcm", "sample_rate": rate, "speech_rate": speech_rate}}
        t0 = time.perf_counter()
        c = self._take()
        ok = False
        try:
            ws = c.ws
            ws.send(frame(EV["StartSession"], {"event": EV["StartSession"], "req_params": params}, sid))
            ws.send(frame(EV["TaskRequest"], {"event": EV["TaskRequest"], "req_params": {**params, "text": text}}, sid))
            ws.send(frame(EV["FinishSession"], {}, sid))
            first = True
            while True:
                if cancel is not None and cancel.is_set():
                    ws.send(frame(EV["CancelSession"], {}, sid))
                    self._drain(ws, sid)
                    ok = True
                    return
                m = parse(ws.recv(timeout=self.timeout))
                if m["type"] == ERROR or m["event"] in (EV["SessionFailed"], EV["ConnectionFailed"]):
                    raise RuntimeError(f"volc ws: {EV_NAME.get(m['event'], m['event'])} {m['code']} {m['payload']}")
                if m["event"] == EV["TTSResponse"] and isinstance(m["payload"], (bytes, bytearray)) and m["payload"]:
                    pcm = np.frombuffer(bytes(m["payload"]), dtype="<i2")
                    if first:
                        self.last_ttfb_ms = (time.perf_counter() - t0) * 1000
                        first = False
                    yield pcm
                elif m["event"] == EV["SessionFinished"]:
                    ok = True
                    return
        finally:
            if ok:
                self._give(c)
            else:
                self.errors += 1
                c.close()

    def _drain(self, ws, sid: str) -> None:
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            m = parse(ws.recv(timeout=self.timeout))
            if m["event"] in (EV["SessionFinished"], EV["SessionCanceled"], EV["SessionFailed"]) or m["type"] == ERROR:
                return
