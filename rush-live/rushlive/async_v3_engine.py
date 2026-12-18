"""AsyncV3Engine: RushEngine-compatible adapter for the local Async-v3 (Mac MLX Qwen3.5-2B + Gate v5) service."""
from __future__ import annotations

import base64
import io
import json
import logging
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from .engine import DecodeConfig, Stop, Token, TurnScore
from .paths import SAMPLE_RATE, TICK_SAMPLES, model_spec

log = logging.getLogger(__name__)


@dataclass
class AudioDelta:
    """In-process native TTS PCM24k chunk streamed directly from :8016."""
    clause_idx: int
    text: str = ""
    pcm: Optional[np.ndarray] = None
    sr: int = 24000
    done: bool = False


def _pcm_to_wav_b64(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    pcm_i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _http_json(url: str, payload: Optional[dict] = None, timeout: float = 15.0) -> dict:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class _AsyncAudioFeatures:
    pcm: np.ndarray
    k: int
    last_transcript: str = ""
    transcript_ready: threading.Event = None  # type: ignore[assignment]
    answer_started: bool = False

    def __post_init__(self) -> None:
        if self.transcript_ready is None:
            self.transcript_ready = threading.Event()


class AsyncV3Engine:
    """Drop-in RushEngine adapter talking to `serve_mlx_s2s.py` (`127.0.0.1:8016`)."""

    supports_speaking_state = True
    disable_cloud_tools = False
    disable_speculative = True
    disable_bg_transcript = False

    def __init__(self, model: str = "async-v3-2b-mlx", quant: str = "w4") -> None:
        self.model_id = model
        self.quant = quant
        self.front = None
        self.spec = model_spec(model)
        self.endpoint = str(self.spec.get("endpoint", "http://127.0.0.1:8016")).rstrip("/")
        self._history: List[Dict[str, str]] = []
        self._lock = threading.Lock()
        self._session_id = f"rush-{uuid.uuid4().hex[:12]}"
        self.meta: Dict[str, object] = {
            "model": model,
            "display": self.spec["display"],
            "note": self.spec.get("note"),
            "base": {"name": "Qwen3.5-2B (MLX) + Gate v5", "arch": "async_v3_http", "frozen": True},
            "encoder": {"name": "Qwen3-ASR 125Hz + Gate v5", "rate_hz": 12.5, "frozen": True},
            "quant": quant,
            "weights_mb": 0.0,
            "load_s": 0.0,
            "endpoint": self.endpoint,
        }

    def reset_history(self) -> None:
        with self._lock:
            self._history.clear()
        try:
            _http_json(f"{self.endpoint}/v1/s2s/session/reset", {"session_id": self._session_id}, timeout=1.0)
        except Exception:
            pass

    def _record_turn(self, h: _AsyncAudioFeatures, reply: str, interrupted: bool = False) -> None:
        clean = reply.strip()
        if not clean:
            return
        user_msg = (h.last_transcript or "").strip() or "（语音输入）"
        asst_msg = f"{clean} [INTERRUPTED]".strip() if interrupted else clean
        with self._lock:
            # Prevent duplicate assistant turns if a cancelled speculative draft and final turn race
            if (
                len(self._history) >= 2
                and self._history[-1].get("role") == "assistant"
                and self._history[-1].get("content", "").replace(" [INTERRUPTED]", "").strip() == clean
            ):
                if user_msg != "（语音输入）" and self._history[-2].get("role") == "user":
                    self._history[-2]["content"] = user_msg
                self._history[-1]["content"] = asst_msg
                return
            self._history.append({"role": "user", "content": user_msg})
            self._history.append({"role": "assistant", "content": asst_msg})
            if len(self._history) > 48:
                self._history = self._history[-48:]

    def warmup(self) -> None:
        t0 = time.perf_counter()
        try:
            health = _http_json(f"{self.endpoint}/health", timeout=2.0)
            self.meta["health"] = health
            w_mb = float(health.get("mlx_active_mb") or health.get("rss_mb") or 0.0)
            if w_mb > 0:
                self.meta["weights_mb"] = round(w_mb, 1)
        except Exception as exc:
            raise RuntimeError(f"Async-v3 service unreachable at {self.endpoint}: {exc!r}") from exc
        self.meta["load_s"] = round(time.perf_counter() - t0, 3)

    def features(self, mic_16k: np.ndarray, tts_ref_16k: Optional[np.ndarray], k: int) -> _AsyncAudioFeatures:
        n = min(len(mic_16k), max(1, int(k)) * TICK_SAMPLES)
        pcm = np.asarray(mic_16k[-n:], dtype=np.float32)
        return _AsyncAudioFeatures(pcm=pcm, k=k)

    def turn_score(self, h: _AsyncAudioFeatures, k: int, adapter: str = "turn", assistant_speaking: bool = False) -> TurnScore:
        t0 = time.perf_counter()
        wav_b64 = _pcm_to_wav_b64(h.pcm)
        try:
            res = _http_json(
                f"{self.endpoint}/v1/duplex/gate",
                {"audio_b64": wav_b64, "assistant_speaking": bool(assistant_speaking)},
                timeout=2.5,
            )
            probs = res.get("probs") or {}
            p_listen = float(probs.get("<|listen|>", 0.0))
            p_speak = float(probs.get("<|speak|>", 0.0))
            p_barge = float(probs.get("<|barge_in|>", 0.0))
            gate_ms = float(res.get("latency_ms", res.get("gate_ms", (time.perf_counter() - t0) * 1000.0)))
        except Exception as exc:
            log.warning("AsyncV3Engine.turn_score gate failed: %r", exc)
            p_listen, p_speak, p_barge = 1.0, 0.0, 0.0
            gate_ms = (time.perf_counter() - t0) * 1000.0
        p_ctrl = {
            "<|listen|>": p_listen,
            "<|backchannel|>": 0.0,
            "<|barge_in|>": p_barge,
            "<|estop|>": 0.0,
            "<|tool_call|>": 0.0,
            "<|speak|>": p_speak,
        }
        return TurnScore(p_ctrl=p_ctrl, p_speak=p_speak, reflex=None, k=k, cache=h, adapter_name=adapter, lm_ms=gate_ms)

    def _transcribe_pcm(self, pcm: np.ndarray, timeout: float = 2.0) -> str:
        res = _http_json(
            f"{self.endpoint}/v1/s2s/transcribe",
            {"audio_b64": _pcm_to_wav_b64(pcm), "max_tokens": 48},
            timeout=timeout,
        )
        return str(res.get("transcript") or res.get("text") or "").strip()

    def transcribe(self, ts: TurnScore) -> str:
        cache = ts.cache
        if isinstance(cache, _AsyncAudioFeatures):
            if cache.last_transcript:
                return cache.last_transcript
            if not cache.answer_started:
                for _ in range(10):
                    if cache.answer_started or cache.last_transcript:
                        break
                    time.sleep(0.015)
            if cache.last_transcript:
                return cache.last_transcript
            if cache.answer_started:
                cache.transcript_ready.wait(timeout=3.5)
                return cache.last_transcript
            # Fast synchronous path when answer() has not started (e.g. _stop_check on barge-in)
            try:
                txt = self._transcribe_pcm(cache.pcm, timeout=2.0)
                cache.last_transcript = txt
                cache.transcript_ready.set()
                return txt
            except Exception as exc:
                log.warning("AsyncV3Engine.transcribe fast-path failed: %r", exc)
                cache.transcript_ready.set()
                return ""
        return ""

    def answer(
        self,
        h: _AsyncAudioFeatures,
        k: int,
        interrupted_text: str = "",
        cfg: Optional[DecodeConfig] = None,
        cancel: Optional[threading.Event] = None,
        instructions: str = "",
        stream_audio: bool = False,
        tts_voice: str = "",
        tts_speed: float = 1.0,
        early_transcript: bool = False,
        producer_hint: str = "",
    ) -> Iterator[object]:
        t0 = time.perf_counter()
        h.answer_started = True
        wav_b64 = _pcm_to_wav_b64(h.pcm)
        with self._lock:
            if interrupted_text:
                clean_int = f"{interrupted_text.strip()} [INTERRUPTED]"
                if self._history and self._history[-1].get("role") == "assistant":
                    self._history[-1]["content"] = clean_int
                hist = [dict(m) for m in self._history[-24:]]
                if not hist or hist[-1].get("role") != "assistant":
                    hist.append({"role": "user", "content": "（语音输入）"})
                    hist.append({"role": "assistant", "content": clean_int})
            else:
                hist = [dict(m) for m in self._history[-24:]]
        payload: Dict[str, Any] = {
            "session_id": self._session_id,
            "audio_b64": wav_b64,
            "history": hist,
            "return_audio": False,
            "stream_audio": bool(stream_audio),
            "tts_voice": tts_voice,
            "tts_speed": float(tts_speed),
            "return_transcript": True,
            "early_transcript": bool(early_transcript),
        }
        if interrupted_text:
            payload["interrupted_spoken"] = interrupted_text.strip()
        sys_p = instructions.strip()
        if producer_hint:
            sys_p = f"{sys_p}\n{producer_hint}".strip()
        if sys_p:
            payload["system_prompt"] = sys_p
        url = f"{self.endpoint}/v1/s2s/turn_stream"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson, application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        n_tok = 0
        acc: List[str] = []
        try:
            with opener.open(req, timeout=45.0) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "ndjson" in ctype or "stream" in ctype:
                    for raw in resp:
                        if cancel is not None and cancel.is_set():
                            partial = "".join(acc).strip()
                            if partial:
                                self._record_turn(h, partial, interrupted=True)
                            yield Stop("cancelled", partial, n_tok, (time.perf_counter() - t0) * 1000.0)
                            return
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line:
                            continue
                        if line.startswith("data:"):
                            line = line[5:].strip()
                        if line == "[DONE]":
                            break
                        ev = json.loads(line)
                        etype = ev.get("type")
                        if etype == "transcript":
                            if ev.get("text"):
                                h.last_transcript = str(ev["text"]).strip()
                            h.transcript_ready.set()
                        elif etype == "audio_clause":
                            clause = str(ev.get("text") or "")
                            idx = int(ev.get("clause_idx", 0))
                            if clause:
                                acc.append(clause)
                                n_tok += int(ev.get("n_tokens") or max(1, len(clause)))
                                yield AudioDelta(clause_idx=idx, text=clause, sr=24000)
                                yield Token(id=n_tok - 1, delta=clause)
                        elif etype == "audio_pcm24":
                            idx = int(ev.get("clause_idx", 0))
                            raw_pcm = base64.b64decode(str(ev.get("pcm_b64") or ""))
                            if raw_pcm:
                                pcm_arr = np.frombuffer(raw_pcm, dtype="<i2").copy()
                                yield AudioDelta(clause_idx=idx, pcm=pcm_arr, sr=int(ev.get("sr", 24000)))
                        elif etype == "audio_clause_done":
                            yield AudioDelta(clause_idx=int(ev.get("clause_idx", 0)), done=True)
                        elif etype == "audio_chunk":
                            clause = str(ev.get("text") or "")
                            if clause:
                                acc.append(clause)
                                n_tok += 1
                                yield Token(
                                    id=n_tok - 1,
                                    delta=clause,
                                    hidden_states_b64=str(ev.get("hidden_states_b64") or ""),
                                    hidden_shape=ev.get("hidden_shape"),
                                )
                        elif etype == "done":
                            if ev.get("transcript"):
                                h.last_transcript = str(ev["transcript"]).strip()
                            gate_dropped = (not acc) and (not ev.get("reply_text")) and ev.get("gate_action") == "<|listen|>"
                            if gate_dropped and not (cancel is not None and cancel.is_set()):
                                fallback_txt = h.last_transcript
                                if not fallback_txt and len(h.pcm) > 0:
                                    try:
                                        fallback_txt = self._transcribe_pcm(h.pcm, timeout=2.0)
                                    except Exception as exc:
                                        log.warning("AsyncV3Engine.answer listen-fallback transcribe failed: %r", exc)
                                        fallback_txt = ""
                                if fallback_txt:
                                    h.last_transcript = fallback_txt
                                h.transcript_ready.set()
                                if fallback_txt and not (cancel is not None and cancel.is_set()):
                                    yield from self.text_answer(
                                        fallback_txt,
                                        cfg=cfg,
                                        cancel=cancel,
                                        instructions=instructions,
                                        interrupted_text=interrupted_text,
                                    )
                                    return
                            h.transcript_ready.set()
                            if not acc and ev.get("reply_text"):
                                txt = str(ev["reply_text"]).strip()
                                acc.append(txt)
                                n_tok += 1
                                yield Token(id=n_tok - 1, delta=txt)
                            break
                    reply = "".join(acc).strip()
                else:
                    res = json.loads(resp.read().decode("utf-8"))
                    transcript = str(res.get("transcript", "")).strip()
                    reply = str(res.get("reply_text") or "").strip()
                    h.last_transcript = transcript
                    h.transcript_ready.set()
                    for i, ch in enumerate(reply):
                        if cancel is not None and cancel.is_set():
                            partial = reply[:i].strip()
                            if partial:
                                self._record_turn(h, partial, interrupted=True)
                            yield Stop("cancelled", partial, n_tok, (time.perf_counter() - t0) * 1000.0)
                            return
                        n_tok += 1
                        yield Token(id=i, delta=ch)
        except Exception as exc:
            log.warning("AsyncV3Engine.answer failed: %r", exc)
            partial = "".join(acc).strip()
            if partial:
                self._record_turn(h, partial, interrupted=True)
                yield Stop("error", partial, n_tok, (time.perf_counter() - t0) * 1000.0)
                return
            raise RuntimeError(f"async_v3 upstream failed: {exc!r}") from exc
        finally:
            h.transcript_ready.set()
        self._record_turn(h, reply, interrupted=False)
        yield Stop("eot", reply, n_tok, (time.perf_counter() - t0) * 1000.0)

    def dispatch_tool(self, name: str, args: dict) -> dict:
        return _http_json(f"{self.endpoint}/v1/tools/dispatch", {"tool": name, "args": args}, timeout=5.0)

    def poll_tool_events(self) -> List[dict]:
        res = _http_json(f"{self.endpoint}/v1/tools/events", timeout=2.0)
        return list(res.get("events") or [])

    def text_answer(
        self,
        text: str,
        cfg: Optional[DecodeConfig] = None,
        cancel: Optional[threading.Event] = None,
        instructions: str = "",
        interrupted_text: str = "",
        stream_audio: bool = False,
        tts_voice: str = "",
        tts_speed: float = 1.0,
        producer_hint: str = "",
    ) -> Iterator[object]:
        """Native zero-cascade text turn sharing the exact same Hybrid KV+DeltaNet session_id (no macOS `say` TTS!)."""
        t0 = time.perf_counter()
        with self._lock:
            if interrupted_text:
                clean_int = f"{interrupted_text.strip()} [INTERRUPTED]"
                if self._history and self._history[-1].get("role") == "assistant":
                    self._history[-1]["content"] = clean_int
            hist = [dict(m) for m in self._history[-24:]]
        payload: Dict[str, Any] = {
            "session_id": self._session_id,
            "text": text,
            "history": hist,
            "return_audio": False,
            "stream_audio": bool(stream_audio),
            "tts_voice": tts_voice,
            "tts_speed": float(tts_speed),
            "return_transcript": False,
        }
        if interrupted_text:
            payload["interrupted_spoken"] = interrupted_text.strip()
        sys_p = instructions.strip()
        if producer_hint:
            sys_p = f"{sys_p}\n{producer_hint}".strip()
        if sys_p:
            payload["system_prompt"] = sys_p
        url = f"{self.endpoint}/v1/s2s/turn_stream"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson, application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        h_stub = _AsyncAudioFeatures(pcm=np.zeros(0, dtype=np.float32), k=1, last_transcript=text)
        n_tok = 0
        acc: List[str] = []
        try:
            with opener.open(req, timeout=45.0) as resp:
                for raw in resp:
                    if cancel is not None and cancel.is_set():
                        partial = "".join(acc).strip()
                        if partial:
                            self._record_turn(h_stub, partial, interrupted=True)
                        yield Stop("cancelled", partial, n_tok, (time.perf_counter() - t0) * 1000.0)
                        return
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line or line == "[DONE]":
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    ev = json.loads(line)
                    etype = ev.get("type")
                    if etype == "audio_clause":
                        clause = str(ev.get("text") or "")
                        idx = int(ev.get("clause_idx", 0))
                        if clause:
                            acc.append(clause)
                            n_tok += int(ev.get("n_tokens") or max(1, len(clause)))
                            yield AudioDelta(clause_idx=idx, text=clause, sr=24000)
                            yield Token(id=n_tok - 1, delta=clause)
                    elif etype == "audio_pcm24":
                        idx = int(ev.get("clause_idx", 0))
                        raw_pcm = base64.b64decode(str(ev.get("pcm_b64") or ""))
                        if raw_pcm:
                            pcm_arr = np.frombuffer(raw_pcm, dtype="<i2").copy()
                            yield AudioDelta(clause_idx=idx, pcm=pcm_arr, sr=int(ev.get("sr", 24000)))
                    elif etype == "audio_clause_done":
                        yield AudioDelta(clause_idx=int(ev.get("clause_idx", 0)), done=True)
                    elif etype == "audio_chunk":
                        clause = str(ev.get("text") or "")
                        if clause:
                            acc.append(clause)
                            n_tok += 1
                            yield Token(
                                id=n_tok - 1,
                                delta=clause,
                                hidden_states_b64=str(ev.get("hidden_states_b64") or ""),
                                hidden_shape=ev.get("hidden_shape"),
                            )
                    elif etype == "done":
                        if not acc and ev.get("reply_text"):
                            txt = str(ev["reply_text"]).strip()
                            acc.append(txt)
                            n_tok += 1
                            yield Token(id=n_tok - 1, delta=txt)
                        break
        except Exception as exc:
            log.warning("AsyncV3Engine.text_answer failed: %r", exc)
            partial = "".join(acc).strip()
            if partial:
                self._record_turn(h_stub, partial, interrupted=True)
                yield Stop("error", partial, n_tok, (time.perf_counter() - t0) * 1000.0)
                return
            raise RuntimeError(f"async_v3 text upstream failed: {exc!r}") from exc
        reply = "".join(acc).strip()
        self._record_turn(h_stub, reply, interrupted=False)
        yield Stop("eot", reply, n_tok, (time.perf_counter() - t0) * 1000.0)
