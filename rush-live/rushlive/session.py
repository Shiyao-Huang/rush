"""LiveSession: one full-duplex conversation over the shared RushEngine (GPT-Live semantics).

Threads per session
  perception  every 160 ms input tick: VAD -> policy; at pauses runs the Rush turn adapter
  pacer       sends output audio at real time (+160 ms lead) on the session timeline
  response    decode (answer adapter / base text path) -> speakable segments -> on-device TTS

Turn-taking policy (each decision records its source in rush.turn / rush.interrupt / trace)
  speech presence     energy VAD (acoustic)
  end of turn         first silent tick: turn adapter P(<|speak|>) on the utterance ending at the last
                      speech tick (calibrated "tail-0" signal: complete ~0.9-1.0 vs cut-off ~0-0.3);
                      later ticks: P(speak) once >= 480 ms silent; fallback at max_silence_ms
  barge-in            overlapping user speech >= barge_in.min_ms while Rush is audible; shorter = backchannel
  context after cut   spoken prefix of the interrupted reply + <|barge_in|> (training "interruption_recovery")
"""
from __future__ import annotations

import json
import re
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, Iterator, List, Optional

import mlx.core as mx
import numpy as np
from scipy.signal import resample_poly

from .audio import AudioRing, StreamResampler, VoiceVAD, echo_coherence, frame_db
from .engine import DecodeConfig, Route, RushEngine, Stop, Token
from .paths import MAX_UTTERANCE_TICKS, RUNS_DIR, TICK_MS, TICK_SAMPLES
from .protocol import encode_pcm16
from .tools import FILLER as TOOL_FILLER, UNAVAILABLE as TOOL_UNAVAILABLE, needs_web
from .tts import TTSHub, language_of, segments

PREROLL_TICKS = 1  # calibration (probe 2026-11-30): 1 tick preroll scores ends higher than 2
MIN_SPEECH_TICKS = 3
MIN_EOU_SILENT_TICKS = 4  # 640 ms pause before semantic end (prevents premature 320 ms mid-sentence cuts)
TOOL_WAIT_S = 1.5  # longest the reply is held for the zh transcript that decides tool routing
# 480 ms of the user's voice while Rush is still silent = the turn end was premature. Was 640 ms: with the energy VAD,
# noise caused false resumes; VoiceVAD rejects that noise, and 640 ms lost the race against the reply's first audio
# on the 0.7 s mid-sentence pause case (0.8B answered only 「给我推荐一部」, cases_20261130-1158 / -12xx).
RESUME_TICKS = 3
ECHO_REJECT_P = 0.35
SILENCE_MIN_P = 0.45  # silence-fallback turns below this peak P(speak) are noise/phantom triggers, not real requests
SPEC_MIN_SILENT_TICKS = 2  # wait 320 ms before speculative decode to avoid 66% mid-sentence waste & GPU lock stalls
SPEC_P = 0.45
INTERRUPT_CONTEXT_CHARS = 48
STOP_WORDS_ZH = ("停", "等一下", "等等", "等会", "别说", "不要说", "打住", "暂停", "安静", "闭嘴", "不用了", "算了")  # spoken tail kept as "interrupted reply" context (long related prefixes confused 0.3B)
MERGE_WINDOW_MS = 1500  # barge-in this soon after Rush started = the user was still mid-turn
ECHO_MAX_LAG_MS = 300
ECHO_COHERENCE = 0.25  # calibrated for MacBook speaker-to-mic reverb (real echo NCC ~0.10-0.30, not 0.9+)
PLAYBACK_VAD_BOOST_DB = 4.0  # extra SNR margin while Rush is playing audio to prevent self-echo barge-in
MIN_BACKCHANNEL_TICKS = 2  # ignore 1-tick (160 ms) echo/click spikes during playback
ECHO_DELAY_MS = 120
OUT_LEAD_MS = 160
OUT_CHUNK_MS = 80
SR = 16000


def _first_segment_ready(text: str, first_min_chars: int = 6) -> bool:
    """Mirrors tts.segments(): a sentence end, or a clause break once >= first_min_chars."""
    if re.search(r"[。！？!?；;\n]|[.](?=\s)", text):
        return True
    return len(text) >= first_min_chars and re.search(r"[，,、：:]", text[first_min_chars - 1:]) is not None


@dataclass
class Segment:
    text: str
    pcm: np.ndarray  # int16 at session rate; grows while a streaming TTS (Volcengine) delivers chunks
    start_ms: Optional[float] = None
    end_ms: Optional[float] = None
    pos: int = 0  # samples already sent
    done: bool = False  # TTS finished delivering audio for this segment


def _first_out(r) -> Optional[float]:
    """ms from a response's start to its first output the user perceives (voice: audio; text-only: text)."""
    if r is None:
        return None
    return r.first_audio_ms if r.first_audio_ms is not None else r.first_text_ms


def _estimate_ms(text: str) -> float:
    """Spoken-duration estimate for caption timing before a streamed segment is complete."""
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z]+", text))
    pauses = len(re.findall(r"[，,。.!！?？；;：:]", text))
    return 1000.0 * (zh / 4.6 + en / 2.7 + 0.22 * pauses) + 150.0


@dataclass
class Response:
    id: str
    source: str
    turn_id: Optional[str]
    started_ms: float
    started_wall: float
    cancel: threading.Event = field(default_factory=threading.Event)
    segments: List[Segment] = field(default_factory=list)
    decoded: str = ""
    decode_done: bool = False
    stop: Optional[Stop] = None
    first_token_ms: Optional[float] = None
    first_audio_ms: Optional[float] = None
    finished: bool = False
    voice: Optional[str] = None
    transcript_job: Optional[Callable[[], None]] = None
    confirmed: threading.Event = field(default_factory=threading.Event)
    held: List[Segment] = field(default_factory=list)
    spec_utt_start: Optional[int] = None  # set while speculative (decoded before the turn end was confirmed)
    first_token_wall: Optional[float] = None
    tts_ttfb_ms: Optional[float] = None  # first audio chunk of the first segment, measured at the TTS client
    route: Optional[dict] = None  # DualFFN-MoE expert choice for this reply (0.3B)
    early_text: Optional[str] = None  # zh transcript computed while the reply was speculative (tool routing)
    early_done: threading.Event = field(default_factory=threading.Event)
    text_mode: bool = False  # rush.output.audio = false: no TTS, the text streams to the client as it decodes
    first_text_ms: Optional[float] = None  # text-only: response start (turn end) -> first text on screen
    spec_lead_ms: Optional[float] = None  # how long before the confirmed turn end the draft started decoding
    n_tokens: int = 0
    emitted: str = ""  # text-only: text already sent to the client
    wait_ms: float = 0.0  # time the speculative decoder sat paused waiting for the turn end (not decoding)
    last_token_wall: Optional[float] = None
    pause_pending_ms: float = 0.0  # a draft pause counts toward wait_ms only once a later token proves it sat mid-reply


class LiveSession:
    def __init__(self, engine: RushEngine, tts: TTSHub, cfg: dict, emit: Callable[[dict], None], tools=None) -> None:
        self.id = "sess_" + uuid.uuid4().hex[:10]
        self.engine, self.tts, self.cfg, self._emit = engine, tts, cfg, emit
        self.tools = tools  # WebSearchTool (Zhipu MCP + GLM) or None
        self.rate = int(cfg["rate"])
        self.decode_cfg = DecodeConfig(max_sentences=3, soft_units=36, hard_units=80)
        self.lock = threading.RLock()
        self.cv = threading.Condition()
        self.in_rs = StreamResampler(self.rate, SR)
        self.in16 = AudioRing(SR * 90)
        self.out16 = AudioRing(SR * 90)
        self.n16 = 0
        self._push_wall = time.monotonic()
        self.muted = False
        self.vad = VoiceVAD(margin_db=cfg["rush"]["vad"]["threshold_db"])  # energy AND voicing: noise is not speech
        self.behind = 0  # perception ticks already queued behind the one being processed (catch-up mode)
        self.pending = None  # (spec, turn_id, cause, sc, transcript_done) while a tool-routing decision waits
        self.state = "listening"
        self.turn_seq = 0
        self.resp_seq = 0
        self.turn_id: Optional[str] = None
        self.utt_start: Optional[int] = None
        self.last_speech: Optional[int] = None
        self.speech_ticks = 0
        self.last_score = None
        self.ep_pmax = 0.0
        self.prev_turn: Optional[dict] = None
        self.resp: Optional[Response] = None
        self.spec: Optional[Response] = None
        self.turn_from_barge = False
        self.gate = None
        self.out_q: Deque[Segment] = deque()
        self.out_cursor_ms = 0.0
        self.pending_interrupted = ""
        self.ov_onset: Optional[int] = None
        self.ov_ticks = 0
        self.closed = threading.Event()
        self.tick_hist: Deque[float] = deque(maxlen=64)
        self.compute_win: Deque[tuple] = deque(maxlen=40)
        self.created = time.time()
        self.last_usage = time.monotonic()
        self.run_dir = RUNS_DIR / time.strftime("%Y%m%d") / self.id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._trace = open(self.run_dir / "trace.jsonl", "a", encoding="utf-8")
        self._trace_lock = threading.Lock()
        (self.run_dir / "meta.json").write_text(json.dumps({
            "session_id": self.id, "created": self.created, "config": cfg, "engine": engine.meta,
            "decode": self.decode_cfg.__dict__, "policy": {"preroll_ticks": PREROLL_TICKS, "min_speech_ticks": MIN_SPEECH_TICKS,
                                                           "echo_delay_ms": ECHO_DELAY_MS, "out_lead_ms": OUT_LEAD_MS},
        }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        threading.Thread(target=self._perception_loop, daemon=True, name=f"{self.id}-perception").start()
        threading.Thread(target=self._pacer_loop, daemon=True, name=f"{self.id}-pacer").start()

    # ================================================================== io
    def emit(self, ev: dict) -> None:
        self._emit(ev)
        if ev.get("type") != "session.output_audio.delta":
            self.trace("server", ev)

    def trace(self, kind: str, payload: dict) -> None:
        with self._trace_lock:
            if not self._trace.closed:
                self._trace.write(json.dumps({"t": round(self.now_ms(), 1), "kind": kind, "ev": payload},
                                             ensure_ascii=False, default=str) + "\n")

    def now_ms(self) -> float:
        return self.n16 / 16.0 + min(250.0, (time.monotonic() - self._push_wall) * 1000.0)

    def push_audio(self, x: np.ndarray) -> None:
        y = self.in_rs.push(x)
        if self.muted:
            y = np.zeros_like(y)
        with self.cv:
            self.in16.write(self.n16, y)
            self.n16 += len(y)
            self._push_wall = time.monotonic()
            self.cv.notify_all()

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def close(self, reason: str = "close_requested") -> dict:
        if self.closed.is_set():
            return {"type": "session.closed", "reason": reason, "usage": {"seconds": int(self.n16 / SR)}}
        self.closed.set()
        with self.lock:
            self._drop_pending("closed")
            if self.resp:
                self.resp.cancel.set()
            self._set_state("closed", reason)
        with self.cv:
            self.cv.notify_all()
        ev = {"type": "session.closed", "reason": reason, "usage": {"seconds": int(self.n16 / SR)}}
        self.trace("server", ev)
        with self._trace_lock:
            self._trace.close()
        return ev

    # ================================================================== state helpers
    def _set_state(self, new: str, cause: str) -> None:
        if new == self.state:
            return
        prev, self.state = self.state, new
        self.emit({"type": "rush.state", "state": new, "prev": prev, "at_ms": round(self.now_ms()), "cause": cause})

    def _ai_audible(self, t: int) -> bool:
        r = self.resp
        if r is None or not r.segments:
            return False
        t_ms = t * TICK_MS
        last_end = max((s.end_ms or 0.0) for s in r.segments)
        return self.state == "speaking" or (last_end + ECHO_DELAY_MS) > t_ms

    def _ref_env_db(self, t: int) -> Optional[np.ndarray]:
        """Per 20 ms frame of tick t: max playback-reference energy over echo delays 40-240 ms."""
        fr = 320
        seg = self.out16.read(t * TICK_SAMPLES - 12 * fr, (t + 1) * TICK_SAMPLES)
        if float(np.max(np.abs(seg))) < 1e-4:
            return None
        e = frame_db(seg, fr)  # 12 history frames + 8 tick frames
        return np.array([e[j + 12 - 12: j + 12 - 1].max() for j in range(8)])

    def _tts_ref(self, lo: int, hi: int) -> Optional[np.ndarray]:
        d = int(ECHO_DELAY_MS * 16)
        ref = self.out16.read(lo * TICK_SAMPLES - d, (hi + 1) * TICK_SAMPLES - d)
        return ref if float(np.max(np.abs(ref))) > 1e-4 else None

    # ================================================================== perception
    def _perception_loop(self) -> None:
        t = 0
        while not self.closed.is_set():
            with self.cv:
                while self.n16 < (t + 1) * TICK_SAMPLES and not self.closed.is_set():
                    self.cv.wait(0.5)
            if self.closed.is_set():
                break
            # Catch-up: if compute fell behind real time, stale silent ticks skip the turn head (see _policy_user)
            # instead of each paying for a full re-encode — otherwise every decision lags further (seen: 28 s).
            self.behind = max(0, self.n16 // TICK_SAMPLES - (t + 1))
            try:
                self._tick(t)
            except Exception as exc:  # keep the session alive; surface the failure
                self.emit({"type": "error", "error": {"type": "server_error", "code": "tick_failed", "message": repr(exc)[:300]}})
            t += 1

    def _tick(self, t: int) -> None:
        w0 = time.perf_counter()
        mic = self.in16.read(t * TICK_SAMPLES, (t + 1) * TICK_SAMPLES)
        ai = self._ai_audible(t) or self._ref_env_db(t) is not None
        self.vad.margin_db = float(self.cfg["rush"]["vad"]["threshold_db"]) + (PLAYBACK_VAD_BOOST_DB if ai else 0.0)  # live-tunable + playback echo guard
        # "thinking" = the turn just ended but Rush is silent: the user may still be mid-sentence, so it uses the
        # in-turn (lenient) rule; noise is kept out by voicing, not by strictness here
        level, speech, _, _ = self.vad.process(mic, ai_speaking=ai,
                                               in_turn=self.state in ("user_speaking", "endpointing", "thinking"))
        info = {"p_speak": None, "reflex": None, "enc_ms": 0.0, "lm_ms": 0.0}
        with self.lock:
            st = self.state
            if st == "listening":
                if speech:
                    self._start_utterance(t)
            elif st in ("user_speaking", "endpointing"):
                self._policy_user(t, speech, info)
            elif st == "thinking":
                self._policy_thinking(t, speech)
            elif st == "speaking":
                if self.resp is not None and self.resp.text_mode:
                    self._policy_text_reply(t, speech)
                else:
                    self._policy_overlap(t, speech)
        tick_ms = (time.perf_counter() - w0) * 1000.0
        self.tick_hist.append(tick_ms)
        self.compute_win.append((t, tick_ms))
        rec = {"t_ms": t * TICK_MS, "mic_db": round(level, 1), "speech": bool(speech), "ai_speaking": bool(ai),
               "p_speak": None if info["p_speak"] is None else round(info["p_speak"], 4), "reflex": info["reflex"],
               "enc_ms": round(info["enc_ms"], 1), "lm_ms": round(info["lm_ms"], 1), "tick_ms": round(tick_ms, 1)}
        self.trace("tick", rec)
        if self.cfg["rush"]["telemetry"]:
            self._emit({"type": "rush.tick", **rec})
            if t % 6 == 0:
                self._emit_metrics(t)
        if time.monotonic() - self.last_usage > 10:
            self.last_usage = time.monotonic()
            kv = (self.last_score.k * 2 if self.last_score else 0)
            self.emit({"type": "session.usage.updated", "usage": {"seconds": int(self.n16 / SR)},
                       "context_window": {"usage_ratio": round(kv / 40960.0, 4)}})

    def _emit_metrics(self, t: int) -> None:
        recent = [ms for (tt, ms) in self.compute_win if tt > t - 31]
        hist = sorted(self.tick_hist)
        self._emit({
            "type": "rush.metrics", "t_ms": t * TICK_MS,
            "rtf": round(sum(recent) / max(1.0, len(recent) * TICK_MS), 3),
            "mem_mb": round(mx.get_active_memory() / 2 ** 20, 1), "peak_mem_mb": round(mx.get_peak_memory() / 2 ** 20, 1),
            "tick_p50_ms": round(hist[len(hist) // 2], 1) if hist else 0.0,
            "tick_p95_ms": round(hist[int(len(hist) * 0.95) - 1], 1) if len(hist) > 1 else 0.0,
            "quant": self.engine.quant,
            "kv_tokens": {"turn": (self.last_score.k * 2 - 1) if self.last_score else 0},
        })

    # ------------------------------------------------------------------ user turn
    def _start_utterance(self, t: int) -> None:
        self.turn_seq += 1
        self.turn_id = f"turn_{self.turn_seq}"
        self.utt_start = max(0, t - PREROLL_TICKS)
        self.last_speech = t
        self.speech_ticks = 1
        self.last_score = None
        self.ep_pmax = 0.0
        self.turn_from_barge = False
        self.gate = None
        self.emit({"type": "rush.turn", "phase": "start", "turn_id": self.turn_id, "at_ms": t * TICK_MS})
        self._set_state("user_speaking", "speech")

    def _score(self, lo: int, hi: int, info: dict):
        if hi - lo + 1 > MAX_UTTERANCE_TICKS:
            lo = hi - MAX_UTTERANCE_TICKS + 1
        k = hi - lo + 1
        mic = self.in16.read(lo * TICK_SAMPLES, (hi + 1) * TICK_SAMPLES)
        ref = self._tts_ref(lo, hi)
        t0 = time.perf_counter()
        h = self.engine.features(mic, ref, k)
        t1 = time.perf_counter()
        ts = self.engine.turn_score(h, k)
        t2 = time.perf_counter()
        info.update(p_speak=ts.p_speak, reflex=ts.reflex, enc_ms=(t1 - t0) * 1000, lm_ms=(t2 - t1) * 1000)
        sc = type("Score", (), {})()
        sc.p, sc.h, sc.k, sc.ts, sc.lo, sc.hi, sc.ms = ts.p_speak, h, k, ts, lo, hi, (t2 - t0) * 1000
        sc.has_ref = ref is not None
        self.last_score = sc
        return sc

    def _policy_user(self, t: int, speech: bool, info: dict) -> None:
        ep = self.cfg["rush"]["endpointing"]
        if speech:
            self.last_speech = t
            self.speech_ticks += 1
            self.gate = None  # an in-flight stop-check is stale once the user keeps talking
            self._drop_spec("speech_resumed")
            if self.state == "endpointing":
                self.ep_pmax = 0.0
                self._set_state("user_speaking", "speech_resumed")
            if t - self.utt_start + 1 > MAX_UTTERANCE_TICKS:
                # Still talking past the longest training clip (12 s): keep listening and slide the window to the
                # latest 12 s. (Ending the turn here made continued speech cancel every reply in a loop.)
                self.utt_start = t - MAX_UTTERANCE_TICKS + 1
            return
        silent = t - self.last_speech
        if self.state == "user_speaking":
            self._set_state("endpointing", "pause")
        silent_ms = silent * TICK_MS
        if self.speech_ticks < MIN_SPEECH_TICKS:
            if silent_ms >= 480:
                self._abandon(t, "too_short")
            return
        if self.behind and silent_ms < ep["max_silence_ms"]:
            return  # stale tick: score only the newest one (silence keeps counting from last_speech)
        # Context = utterance incl. the trailing silence seen so far (what training clips look like at <|speak|>).
        sc = self._score(self.utt_start, t, info)
        self.ep_pmax = max(self.ep_pmax, sc.p)
        pol = self.engine.spec.get("policy") or {}
        if silent >= SPEC_MIN_SILENT_TICKS and self.spec is None and sc.p >= SPEC_P:
            self._start_spec(sc)  # decode the reply now; audio is held until the turn end is confirmed
        if silent == 1 and pol.get("eou_s1") and sc.p >= pol["eou_s1"]:
            self._decide_end(t, "semantic", sc)  # model-specific: this head is calibrated at the 1st silent tick
        elif silent >= MIN_EOU_SILENT_TICKS and pol.get("semantic", True) and sc.p >= ep["eou_threshold"]:
            self._decide_end(t, "semantic", sc)
        elif silent_ms >= ep["max_silence_ms"]:
            if pol.get("echo_reject", True) and sc.has_ref and self.ep_pmax < ECHO_REJECT_P:
                # The turn overlapped Rush's own playback and the dual-channel [mic; tts_ref] turn head never
                # believed a user turn ended: treat it as residual echo, not a request.
                self._abandon(t, "echo_rejected", p_max=round(self.ep_pmax, 4))
            elif pol.get("semantic", True) and self.ep_pmax < SILENCE_MIN_P:
                # Low-confidence silence fallback (e.g. desk noise / cough / breath): drop instead of babbling.
                self._abandon(t, "low_p_silence", p_max=round(self.ep_pmax, 4))
            else:
                self._decide_end(t, "silence", sc)

    def _decide_end(self, t: int, cause: str, sc) -> None:
        """Turns that interrupted Rush are first transcribed (zh): a stop command means "be quiet", not a question."""
        if not getattr(self, "turn_from_barge", False):
            self._end_turn(t, cause, sc)
            return
        if self.gate is not None:
            return  # stop-check already in flight
        merged = getattr(self, "barge_merged", False)
        # A merged turn = earlier question + what was said over Rush; judge only the part said over Rush.
        gate_sc = self._score(max(self.utt_start, self.barge_onset - PREROLL_TICKS), t, {}) if merged else sc
        token = object()
        self.gate = token
        threading.Thread(target=self._stop_check, args=(token, t, cause, sc, gate_sc, merged, self.turn_id),
                         daemon=True).start()

    def _stop_check(self, token, t: int, cause: str, sc, gate_sc, merged: bool, turn_id: str) -> None:
        t0 = time.perf_counter()
        try:
            text = self.engine.transcribe(gate_sc.ts)  # consumes gate_sc.ts.cache
        except Exception:
            text = ""
        with self.lock:
            if self.gate is not token or self.turn_id != turn_id or self.state != "endpointing":
                return
            self.gate = None
            zh = bool(text) and language_of(text) == "zh"
            stop = zh and any(w in text for w in STOP_WORDS_ZH)
            self.trace("stop_check", {"turn_id": turn_id, "text": text, "zh": zh, "stop": stop, "merged": merged,
                                      "ms": round((time.perf_counter() - t0) * 1000, 1)})
            if zh and (stop or not merged):  # merged + not stop: the full-turn transcript job covers it
                self.emit({"type": "session.input_transcript.delta", "delta": text, "turn_id": turn_id,
                           "start_ms": gate_sc.lo * TICK_MS, "end_ms": (gate_sc.hi + 1) * TICK_MS})
            if stop:
                self.pending_interrupted = ""
                self._abandon(t, "stop_command", transcript=text)
                return
            self.turn_from_barge = False
            self._end_turn(t, cause, sc, transcript_done=not merged, known_text=text if (zh and not merged) else None)

    def _start_spec(self, sc) -> None:
        interrupted = self.pending_interrupted
        r = Response(id="spec", source="speech", turn_id=self.turn_id, started_ms=self.now_ms(),
                     started_wall=time.perf_counter(), spec_utt_start=self.utt_start, text_mode=self._text_mode())
        self.spec = r
        if self._web_route():
            # transcribe now, in parallel with the draft: by the confirmed turn end (>= 3 ticks later) the text is
            # ready, so tool routing costs no latency; the caption reuses it (the turn cache is consumed once)
            r.transcript_job = lambda: self._emit_early_transcript(sc, r.turn_id, r)
            threading.Thread(target=self._early_transcribe, args=(r, sc), daemon=True).start()
        else:
            r.transcript_job = lambda: self._emit_transcript(sc, r.turn_id, r)
        self.trace("spec_start", {"turn_id": self.turn_id, "p_speak": round(sc.p, 4), "context_ticks": sc.k})
        self._launch(r, lambda: self.engine.answer(sc.h, sc.k, interrupted_text=interrupted, cfg=self.decode_cfg,
                                                   cancel=r.cancel, instructions=self.cfg.get("instructions") or ""))

    def _drop_spec(self, why: str) -> None:
        if self.spec is not None:
            self.spec.cancel.set()
            self.spec.finished = True
            self.spec.confirmed.set()  # release its response thread (it sees `cancel` and exits)
            self.trace("spec_drop", {"turn_id": self.spec.turn_id, "why": why})
            self.spec = None

    def _abandon(self, t: int, cause: str, **extra) -> None:
        self.gate = None
        self._drop_spec(cause)
        self.emit({"type": "rush.turn", "phase": "abandoned", "turn_id": self.turn_id, "at_ms": t * TICK_MS,
                   "cause": cause, **extra})
        self.turn_id = None
        self._set_state("listening", cause)

    def _end_turn(self, t: int, cause: str, sc, transcript_done: bool = False, known_text: Optional[str] = None) -> None:
        silent_ms = (t - self.last_speech) * TICK_MS
        self.emit({"type": "rush.turn", "phase": "end", "turn_id": self.turn_id, "at_ms": round(self.now_ms()),
                   "cause": cause, "p_speak": round(sc.p, 4), "silence_ms": silent_ms,
                   "utterance_ms": (self.last_speech - self.utt_start + 1) * TICK_MS, "decide_ms": round(sc.ms, 1),
                   "context_ticks": sc.k, "tts_ref": sc.has_ref})
        interrupted, self.pending_interrupted = self.pending_interrupted, ""
        turn_id = self.turn_id
        self.prev_turn = {"utt_start": self.utt_start, "turn_id": turn_id, "end_ms": self.now_ms(),
                          "speech_ticks": self.speech_ticks}
        spec = self.spec
        if spec is not None and spec.spec_utt_start == self.utt_start and not spec.cancel.is_set():
            if self._web_route() and not known_text and not spec.early_done.is_set():
                # tools on but the zh transcript is still decoding (0.8B under load: up to ~2 s): hold the draft's
                # audio until it is known (<= TOOL_WAIT_S), then route to the tool or release the draft
                self.spec = None
                self.pending = (spec, turn_id, cause, sc, transcript_done)
                self._set_state("thinking", cause)
                threading.Thread(target=self._await_transcript, args=(self.pending,), daemon=True).start()
                return
            text = known_text or (spec.early_text if spec.early_done.is_set() else None)
            if self._web_route() and text and language_of(text) == "zh" and needs_web(text):
                self._drop_spec("tool")  # the draft never played; the tool answers instead
                if not known_text:
                    self._emit_transcript_text(turn_id, text, sc)
                self._web_turn(turn_id, text, cause)
                return
            self.spec = None
            if transcript_done:
                spec.transcript_job = None
            self._adopt_spec(spec, turn_id)
            self._set_state("thinking", cause)
            return
        self._drop_spec("context_changed")

        def gen():
            return self.engine.answer(sc.h, sc.k, interrupted_text=interrupted, cfg=self.decode_cfg, cancel=resp.cancel,
                                      instructions=self.cfg.get("instructions") or "")

        resp = self._new_response("speech", turn_id)
        if not transcript_done:
            resp.transcript_job = lambda: self._emit_transcript(sc, turn_id, resp)
        self._set_state("thinking", cause)
        self._launch(resp, gen)

    def _adopt_spec(self, r: Response, turn_id: str) -> None:
        """The turn end is confirmed: the speculative reply becomes the live response."""
        lead_ms = (time.perf_counter() - r.started_wall) * 1000.0
        old = self._new_response("speech", turn_id, adopt=r)
        assert old is r
        r.started_wall = time.perf_counter()  # latency is measured from the confirmed turn end
        r.spec_lead_ms = lead_ms
        r.started_ms = self.now_ms()
        self.trace("spec_adopt", {"response_id": r.id, "lead_ms": round(lead_ms, 1), "decoded": r.decoded,
                                  "held_segments": len(r.held)})
        if r.first_token_wall is not None:
            r.first_token_ms = 0.0
            self.emit({"type": "rush.response", "phase": "first_token", "response_id": r.id, "at_ms": round(self.now_ms()),
                       "latency_ms": 0.0, "speculative": True, "spec_lead_ms": round(lead_ms, 1)})
        r.confirmed.set()
        self.out_q.extend(r.held)
        r.held.clear()
        if r.decode_done and r.transcript_job:
            threading.Thread(target=r.transcript_job, daemon=True).start()
            r.transcript_job = None

    # ------------------------------------------------------------------ tools
    def _tools_on(self) -> bool:
        return bool(self.tools is not None and self.tools.available and self.cfg["rush"]["tools"]["web_search"])

    def _web_route(self) -> bool:
        """Route zh questions that need fresh facts (天气/新闻/股市/搜一下…) even without a key: Rush then says how to
        turn web search on, instead of the model inventing results (「我已搜索到相关信息」, app session 2026-11-30)."""
        return bool(self.tools is not None and self.cfg["rush"]["tools"]["web_search"])

    def _web_turn(self, turn_id: str, text: str, cause: str) -> None:
        if self._tools_on():
            self._tool_turn(turn_id, text, cause)
            return
        r = self._new_response("tool", turn_id)
        self._set_state("thinking", cause)
        self.emit({"type": "rush.tool", "phase": "unavailable", "name": "web_search", "response_id": r.id,
                   "turn_id": turn_id, "query": text, "reason": "no_key", "at_ms": round(self.now_ms())})

        def gen():
            yield Token(-1, TOOL_UNAVAILABLE)
            yield Stop("eot", TOOL_UNAVAILABLE, 0, 0.0)

        self._launch(r, gen)

    def _text_mode(self) -> bool:
        return not self.cfg["rush"].get("output", {}).get("audio", True)

    def _reply_metrics(self, r: Response) -> dict:
        """Everything measured about one reply so far (also for replies that were cut short)."""
        st = r.stop
        n = st.n_tokens if (st and st.n_tokens) else r.n_tokens
        # generation speed = tokens after the first / time between first and last token, minus the draft's pause for
        # the turn end. Prefill (reading the utterance) is not decoding: it shows up in first_token_ms instead.
        dec = None
        if r.first_token_wall is not None and r.last_token_wall is not None and r.n_tokens >= 2:
            dec = max(1.0, (r.last_token_wall - r.first_token_wall) * 1000.0 - r.wait_ms)
        rd = lambda v: None if v is None else round(v, 1)  # noqa: E731
        return {"mode": "text" if r.text_mode else "voice", "source": r.source,
                "first_token_ms": rd(r.first_token_ms), "first_text_ms": rd(r.first_text_ms),
                "first_audio_ms": rd(r.first_audio_ms), "tts_ttfb_ms": rd(r.tts_ttfb_ms), "spec_lead_ms": rd(r.spec_lead_ms),
                "tokens": n, "chars": len(r.decoded), "decode_ms": rd(dec),
                "decode_tps": round((r.n_tokens - 1) / (dec / 1000.0), 1) if (dec and r.source in ("speech", "text")) else None,
                "total_ms": rd((time.perf_counter() - r.started_wall) * 1000.0)}

    def _await_transcript(self, pending) -> None:
        spec, turn_id, cause, sc, transcript_done = pending
        spec.early_done.wait(TOOL_WAIT_S)
        with self.lock:
            if self.pending is not pending:  # the user kept talking: the draft was dropped meanwhile
                return
            self.pending = None
            text = spec.early_text if spec.early_done.is_set() else None
            self.trace("tool_route", {"turn_id": turn_id, "text": text, "waited": True,
                                      "tool": bool(text and language_of(text) == "zh" and needs_web(text))})
            if text and language_of(text) == "zh" and needs_web(text):
                spec.cancel.set()
                spec.finished = True
                spec.confirmed.set()
                self._emit_transcript_text(turn_id, text, sc)
                self._web_turn(turn_id, text, cause)
                return
            if transcript_done:
                spec.transcript_job = None
            self._adopt_spec(spec, turn_id)

    def _drop_pending(self, why: str) -> None:
        if self.pending is not None:
            spec = self.pending[0]
            self.pending = None
            spec.cancel.set()
            spec.finished = True
            spec.confirmed.set()
            self.trace("spec_drop", {"turn_id": spec.turn_id, "why": why})

    def _early_transcribe(self, r: Response, sc) -> None:
        try:
            r.early_text = self.engine.transcribe(sc.ts)  # consumes sc.ts.cache
        except Exception:
            r.early_text = ""
        r.early_done.set()

    def _emit_early_transcript(self, sc, turn_id: str, r: Response) -> None:
        r.early_done.wait(5.0)
        self._emit_transcript_text(turn_id, r.early_text or "", sc)

    def _emit_transcript_text(self, turn_id: str, text: str, sc) -> None:
        ok = bool(text) and language_of(text) == "zh"
        self.trace("transcript", {"turn_id": turn_id, "text": text, "accepted": ok, "source": "turn adapter ASR mode"})
        if ok:
            self.emit({"type": "session.input_transcript.delta", "delta": text, "turn_id": turn_id,
                       "start_ms": sc.lo * TICK_MS, "end_ms": (sc.hi + 1) * TICK_MS})

    def _tool_turn(self, turn_id: str, text: str, cause: str) -> None:
        """Web search turn: say a short filler at once, search (Zhipu MCP) + answer (GLM), then speak the answer."""
        r = self._new_response("tool", turn_id)
        self._set_state("thinking", cause)
        self.emit({"type": "rush.tool", "phase": "started", "name": "web_search", "response_id": r.id,
                   "turn_id": turn_id, "query": text, "at_ms": round(self.now_ms())})
        tool = self.tools

        def gen():
            yield Token(-1, TOOL_FILLER)
            box: dict = {}

            def work():
                try:
                    box["res"] = tool.run(text, instructions=self.cfg.get("instructions") or "")
                except Exception as exc:
                    box["res"] = {"error": repr(exc)[:200]}

            th = threading.Thread(target=work, daemon=True)
            th.start()
            th.join(3.0)
            if th.is_alive() and not r.cancel.is_set():
                yield Token(-1, "稍等一下，马上就好。")  # Zhipu search can take 2-6 s; never leave dead air
            th.join(25.0)
            res = box.get("res") or {"error": "timeout"}
            answer = res.get("answer") or ("抱歉，联网搜索暂时不可用。" if res.get("error") else "抱歉，我没有查到相关的信息。")
            if r.cancel.is_set():
                return
            self.emit({"type": "rush.tool", "phase": "done", "name": "web_search", "response_id": r.id,
                       "turn_id": turn_id, "at_ms": round(self.now_ms()), "search_ms": res.get("search_ms"),
                       "answer_ms": res.get("answer_ms"), "model": res.get("model"), "error": res.get("error"),
                       "search_query": res.get("query"),
                       "sources": [{"title": x.get("title"), "url": x.get("url"), "site": x.get("site")}
                                   for x in (res.get("results") or [])[:5]]})
            yield Token(-1, answer)
            yield Stop("eot", r.decoded, 0, 0.0)

        self._launch(r, gen)

    def _emit_transcript(self, sc, turn_id: str, resp: Response) -> None:
        try:
            text = self.engine.transcribe(sc.ts)
        except Exception:
            return
        ok = bool(text) and language_of(text) == "zh"
        self.trace("transcript", {"turn_id": turn_id, "text": text, "accepted": ok, "source": "turn adapter ASR mode"})
        if ok:
            self.emit({"type": "session.input_transcript.delta", "delta": text, "turn_id": turn_id,
                       "start_ms": sc.lo * TICK_MS, "end_ms": (sc.hi + 1) * TICK_MS})

    # ------------------------------------------------------------------ overlap / barge-in
    def _policy_thinking(self, t: int, speech: bool) -> None:
        # User kept talking before Rush made a sound: the turn end was premature -> resume the same turn.
        if speech and self.pending is not None:
            self.ov_ticks += 1
            if self.ov_ticks >= RESUME_TICKS:  # same rule as below, for a draft still held for tool routing
                self._drop_pending("resume")
                self.emit({"type": "rush.interrupt", "kind": "resume", "at_ms": t * TICK_MS, "response_id": None})
                self.last_speech = t
                self.speech_ticks += self.ov_ticks
                self.ov_ticks = 0
                self._set_state("user_speaking", "resume")
            return
        if speech:
            self.ov_ticks += 1
            if self.ov_ticks >= RESUME_TICKS and self.resp is not None and self.resp.first_audio_ms is None:
                r = self.resp
                self._cancel_response(r, "resume")
                self.emit({"type": "rush.interrupt", "kind": "resume", "at_ms": t * TICK_MS, "response_id": r.id})
                self.emit({"type": "rush.response", "phase": "interrupted", "response_id": r.id, "at_ms": t * TICK_MS,
                           "spoken_text": "", "unspoken_text": r.decoded, "reason": "resume",
                           "metrics": self._reply_metrics(r)})
                self.last_speech = t
                self.speech_ticks += self.ov_ticks
                self.ov_ticks = 0
                self._set_state("user_speaking", "resume")
        else:
            self.ov_ticks = 0

    def _policy_text_reply(self, t: int, speech: bool) -> None:
        """A text-only reply is on screen: there is nothing to talk over. Speech within MERGE_WINDOW_MS of the first
        text = the turn end was premature -> retract the reply and continue the same turn (like a voice barge-in
        merge); later speech starts a new turn while the reply finishes in the background."""
        r = self.resp
        if not speech:
            self.ov_onset, self.ov_ticks = None, 0
            return
        if self.ov_onset is None:
            self.ov_onset = t
        self.ov_ticks += 1
        fo = _first_out(r)
        if r is not None and r.source == "speech" and fo is not None \
                and self.ov_onset * TICK_MS - (r.started_ms + fo) < MERGE_WINDOW_MS:
            if self.ov_ticks >= RESUME_TICKS:
                self._barge_in(self.ov_onset, t, "barge_in")
            return
        onset, self.ov_onset, self.ov_ticks = self.ov_onset, None, 0
        self._start_utterance(onset)

    def _coherence(self, lo: int, hi: int) -> float:
        lag = int(ECHO_MAX_LAG_MS * 16)
        mic = self.in16.read(lo * TICK_SAMPLES, (hi + 1) * TICK_SAMPLES)
        ref = self.out16.read(lo * TICK_SAMPLES - lag, (hi + 1) * TICK_SAMPLES)
        return echo_coherence(mic, ref, lag)

    def _policy_overlap(self, t: int, speech: bool) -> None:
        if speech:
            if self.ov_onset is None:
                self.ov_onset = t
            self.ov_ticks += 1
            need = max(1, self.cfg["rush"]["barge_in"]["min_ms"] // TICK_MS)
            if self.ov_ticks >= need:
                # judge only the most recent window: a user who starts talking during an echo-triggered
                # candidate must not be averaged away by the echo-only ticks before them
                coh = self._coherence(t - need + 1, t)
                if coh >= ECHO_COHERENCE:
                    self.trace("echo_suppressed", {"onset_ms": self.ov_onset * TICK_MS, "at_ms": t * TICK_MS,
                                                   "coherence": round(coh, 3)})
                    self.ov_onset, self.ov_ticks = t, need - 1  # keep sliding; user speech can still win
                    return
                self._barge_in(max(self.ov_onset, t - need + 1), t, "barge_in", coherence=coh)
            return
        if self.ov_onset is not None and self.ov_ticks >= MIN_BACKCHANNEL_TICKS and self.resp is not None:
            coh = self._coherence(self.ov_onset, t - 1)
            if coh < ECHO_COHERENCE:
                self.emit({"type": "rush.interrupt", "kind": "backchannel", "at_ms": t * TICK_MS,
                           "onset_ms": self.ov_onset * TICK_MS, "duration_ms": self.ov_ticks * TICK_MS,
                           "response_id": self.resp.id, "coherence": round(coh, 3)})
            else:
                self.trace("echo_suppressed", {"onset_ms": self.ov_onset * TICK_MS, "coherence": round(coh, 3)})
        self.ov_onset, self.ov_ticks = None, 0

    def _barge_in(self, onset: int, t: int, kind: str, coherence: Optional[float] = None) -> None:
        r = self.resp
        now = self.now_ms()
        if r is None:
            spoken, unspoken = "", ""
        elif r.text_mode:
            spoken, unspoken = r.emitted, r.decoded[len(r.emitted):]
        else:
            spoken, unspoken = self._split_spoken(r, onset * TICK_MS)
        # Rush jumped in during a pause and the user simply kept going -> continue the user's turn.
        merge = bool(kind == "barge_in" and r is not None and r.source == "speech" and self.prev_turn is not None
                     and _first_out(r) is not None
                     and onset * TICK_MS - (r.started_ms + _first_out(r)) < MERGE_WINDOW_MS
                     and t - self.prev_turn["utt_start"] + 1 <= MAX_UTTERANCE_TICKS)  # merged turn must fit 12 s
        if r:
            self._cancel_response(r, kind)
        self.emit({"type": "rush.interrupt", "kind": kind, "at_ms": round(now), "onset_ms": onset * TICK_MS,
                   "reaction_ms": round(now - onset * TICK_MS), "response_id": r.id if r else None, "merge": merge,
                   "coherence": None if coherence is None else round(coherence, 3)})
        if r:
            self.emit({"type": "rush.response", "phase": "interrupted", "response_id": r.id, "at_ms": round(now),
                       "spoken_text": spoken, "unspoken_text": unspoken, "voice": r.voice, "reason": kind,
                       "metrics": self._reply_metrics(r)})
        self.pending_interrupted = "" if merge else spoken[-INTERRUPT_CONTEXT_CHARS:]
        self.ov_onset, self.ov_ticks = None, 0
        if kind == "cancel":
            self._set_state("listening", "cancel")
            return
        self.turn_seq += 1
        self.turn_id = f"turn_{self.turn_seq}"
        self.utt_start = self.prev_turn["utt_start"] if merge else max(0, onset - PREROLL_TICKS)
        self.last_speech = t
        self.speech_ticks = (t - onset + 1) + (self.prev_turn["speech_ticks"] if merge else 0)
        self.ep_pmax = 0.0
        self.turn_from_barge = True  # its end is gated by a stop-command check (zh transcript)
        self.barge_onset, self.barge_merged = onset, merge
        self.gate = None
        self.emit({"type": "rush.turn", "phase": "start", "turn_id": self.turn_id, "at_ms": onset * TICK_MS,
                   "merged_from": self.prev_turn["turn_id"] if merge else None})
        self._set_state("user_speaking", "barge_in")

    def _split_spoken(self, r: Response, cut_ms: float):
        spoken, unspoken = [], []
        for s in r.segments:
            if s.start_ms is None or s.start_ms >= cut_ms:
                unspoken.append(s.text)
            elif s.end_ms is not None and s.end_ms <= cut_ms:
                spoken.append(s.text)
            else:
                frac = (cut_ms - s.start_ms) / max(1.0, (s.end_ms or cut_ms) - s.start_ms)
                n = int(round(len(s.text) * max(0.0, min(1.0, frac))))
                spoken.append(s.text[:n]); unspoken.append(s.text[n:])
        tail = r.decoded[len("".join(x.text for x in r.segments)):]
        if tail:
            unspoken.append(tail)
        return "".join(spoken).strip(), "".join(unspoken).strip()

    # ================================================================== responses
    def _new_response(self, source: str, turn_id: Optional[str], adopt: Optional[Response] = None) -> Response:
        self._drop_pending("superseded")  # e.g. a typed turn while a draft waited for tool routing
        if self.resp is not None and not self.resp.finished:
            old = self.resp
            spoken, unspoken = ((old.emitted, old.decoded[len(old.emitted):]) if old.text_mode
                                else self._split_spoken(old, self.now_ms()))
            self._cancel_response(old, "superseded")
            self.emit({"type": "rush.response", "phase": "interrupted", "response_id": old.id,
                       "at_ms": round(self.now_ms()), "spoken_text": spoken, "unspoken_text": unspoken,
                       "reason": "superseded", "metrics": self._reply_metrics(old)})
        self.resp_seq += 1
        if adopt is not None:
            r = adopt
            r.id, r.turn_id, r.spec_utt_start = f"resp_{self.resp_seq}", turn_id, None
        else:
            r = Response(id=f"resp_{self.resp_seq}", source=source, turn_id=turn_id, started_ms=self.now_ms(),
                         started_wall=time.perf_counter(), text_mode=self._text_mode())
            r.confirmed.set()
        self.resp = r
        self.ov_onset, self.ov_ticks = None, 0
        self.emit({"type": "rush.response", "phase": "started", "response_id": r.id, "turn_id": turn_id,
                   "at_ms": round(self.now_ms()), "source": source, "speculative": adopt is not None,
                   "mode": "text" if r.text_mode else "voice",
                   "decode": {"temperature": self.decode_cfg.temperature,
                              "repetition_penalty": self.decode_cfg.repetition_penalty,
                              "no_repeat_ngram": self.decode_cfg.no_repeat_ngram,
                              "max_new_tokens": self.decode_cfg.max_new_tokens, "max_sentences": self.decode_cfg.max_sentences,
                              "soft_units": self.decode_cfg.soft_units, "hard_units": self.decode_cfg.hard_units}})
        return r

    def _cancel_response(self, r: Response, why: str) -> None:
        r.cancel.set()
        r.finished = True
        self.out_q.clear()
        now16 = int(self.now_ms() * 16)
        self.out16.write(now16, np.zeros(SR * 20, dtype=np.float32))  # scheduled-but-unplayed audio is gone
        self.out_cursor_ms = self.now_ms()
        self.trace("cancel", {"response_id": r.id, "why": why})
        if self.resp is r:
            self.resp = None

    def _launch(self, r: Response, gen_factory: Callable[[], Iterator[object]]) -> None:
        threading.Thread(target=self._run_response, args=(r, gen_factory), daemon=True, name=f"{self.id}-{r.id}").start()

    def _run_response(self, r: Response, gen_factory: Callable[[], Iterator[object]]) -> None:
        deltas: "queue.Queue" = queue.Queue()

        def decoder():
            try:
                for ev in gen_factory():
                    if r.cancel.is_set():
                        break
                    if isinstance(ev, Token):
                        r.n_tokens += 1
                        r.last_token_wall = time.perf_counter()
                        if r.pause_pending_ms:  # this token came after the draft's pause: the pause was mid-reply
                            r.wait_ms += r.pause_pending_ms
                            r.pause_pending_ms = 0.0
                        if r.first_token_wall is None:
                            with self.lock:
                                r.first_token_wall = time.perf_counter()
                                if r.confirmed.is_set():  # speculative replies report it at adoption
                                    r.first_token_ms = (r.first_token_wall - r.started_wall) * 1000
                                    self.emit({"type": "rush.response", "phase": "first_token", "response_id": r.id,
                                               "at_ms": round(self.now_ms()), "latency_ms": round(r.first_token_ms, 1)})
                        r.decoded += ev.delta
                        deltas.put(ev.delta)
                        if not r.confirmed.is_set() and _first_segment_ready(r.decoded):
                            # speculative draft: stop after the first speakable segment until the turn end is
                            # confirmed, so the draft never competes with the perception tick for the engine
                            w0 = time.perf_counter()
                            r.confirmed.wait()
                            r.pause_pending_ms += (time.perf_counter() - w0) * 1000.0
                            if r.cancel.is_set():
                                break
                    elif isinstance(ev, Route):
                        r.route = {"expert": ev.expert, "p_en": ev.p_en}
                        self.emit({"type": "rush.response", "phase": "routed", "response_id": r.id,
                                   "at_ms": round(self.now_ms()), "expert": ev.expert, "p_en": ev.p_en})
                    elif isinstance(ev, Stop):
                        r.stop = ev
                        if ev.reason in ("repetition", "max_tokens", "concise") and ev.text != r.decoded:
                            deltas.put(("__replace__", ev.text))
                        r.decoded = ev.text if ev.reason in ("repetition", "max_tokens", "concise") else r.decoded
            except Exception as exc:
                self.emit({"type": "error", "error": {"type": "server_error", "code": "decode_failed", "message": repr(exc)[:300]}})
            finally:
                r.decode_done = True
                deltas.put(None)

        threading.Thread(target=decoder, daemon=True).start()
        if r.text_mode:
            self._stream_text(r, deltas)
            return

        def text_iter():
            pending = ""
            while True:
                d = deltas.get()
                if d is None:
                    if pending:
                        yield pending
                    return
                if isinstance(d, tuple):  # final text was trimmed (repetition / unfinished sentence)
                    spoken_so_far = "".join(s.text for s in r.segments)
                    pending = d[1][len(spoken_so_far):] if d[1].startswith(spoken_so_far) else ""
                    continue
                if pending:
                    yield pending
                    pending = ""
                yield d

        try:
            transcript_started = False
            for seg_text in segments(text_iter()):
                if r.cancel.is_set():
                    return
                lang = language_of(r.decoded or seg_text)
                v = self.tts.pick_voice(lang, self.cfg["voice"])
                r.voice = v["name"] if v else None
                with self.lock:
                    if r.cancel.is_set():
                        return
                    seg = Segment(text=seg_text, pcm=np.zeros(0, dtype=np.int16))
                    r.segments.append(seg)
                    if r.confirmed.is_set():
                        self.out_q.append(seg)
                    else:
                        r.held.append(seg)  # speculative: wait for the turn end to be confirmed
                t_seg = time.perf_counter()
                try:
                    for chunk in self.tts.stream(seg_text, v, cancel=r.cancel, rate_hz=self.rate, lang=lang):
                        if r.cancel.is_set():
                            return
                        with self.lock:
                            if r.tts_ttfb_ms is None:
                                r.tts_ttfb_ms = (time.perf_counter() - t_seg) * 1000.0
                            seg.pcm = np.concatenate([seg.pcm, chunk])
                finally:
                    seg.done = True
                if r.cancel.is_set():
                    return
                with self.lock:
                    job = r.transcript_job if (r.confirmed.is_set() and r.decode_done) else None
                    if job:
                        r.transcript_job = None
                if job:
                    threading.Thread(target=job, daemon=True).start()
            r.confirmed.wait()  # a speculative reply that never gets adopted is cancelled -> finished
            with self.lock:
                job, r.transcript_job = r.transcript_job, None
            if job and not r.cancel.is_set():
                threading.Thread(target=job, daemon=True).start()
        except Exception as exc:
            self.emit({"type": "error", "error": {"type": "server_error", "code": "response_failed", "message": repr(exc)[:300]}})

    def _stream_text(self, r: Response, deltas: "queue.Queue") -> None:
        """Text-only reply: forward text the moment it decodes (after the turn end is confirmed). No TTS, no pacing."""
        try:
            while True:
                d = deltas.get()
                if d is None:
                    break
                if isinstance(d, tuple):  # trimmed final text: the done event carries it
                    continue
                r.confirmed.wait()  # a speculative draft shows nothing until the turn end is confirmed
                with self.lock:
                    if r.cancel.is_set() or r.finished:
                        return
                    now = self.now_ms()
                    if r.first_text_ms is None:
                        r.first_text_ms = (time.perf_counter() - r.started_wall) * 1000.0
                        self.emit({"type": "rush.response", "phase": "first_text", "response_id": r.id,
                                   "at_ms": round(now), "latency_ms": round(r.first_text_ms, 1)})
                        self._set_state("speaking", "first_text")
                    r.emitted += d
                    self.emit({"type": "session.output_transcript.delta", "delta": d, "response_id": r.id,
                               "start_ms": round(now), "end_ms": round(now), "text_only": True})
            r.confirmed.wait()
            job = None
            with self.lock:
                if r.cancel.is_set() or r.finished:
                    return
                job, r.transcript_job = r.transcript_job, None
                self._finish_response(r)
            if job:
                threading.Thread(target=job, daemon=True).start()
        except Exception as exc:
            self.emit({"type": "error", "error": {"type": "server_error", "code": "response_failed",
                                                  "message": repr(exc)[:300]}})

    def _finish_response(self, r: Response) -> None:
        r.finished = True
        st = r.stop
        audio_ms = sum(len(s.pcm) for s in r.segments) * 1000.0 / self.rate
        self.emit({"type": "rush.response", "phase": "done", "response_id": r.id, "at_ms": round(self.now_ms()),
                   "text": r.decoded, "tokens": st.n_tokens if st else 0,
                   "decode_tps": self._reply_metrics(r)["decode_tps"],
                   "audio_ms": round(audio_ms), "stop": st.reason if st else "unknown", "voice": r.voice,
                   "route": r.route, "mode": "text" if r.text_mode else "voice", "metrics": self._reply_metrics(r)})
        if self.resp is r:
            self.resp = None
            if self.state in ("speaking", "thinking"):
                self._set_state("listening", "reply_done")

    # ================================================================== output pacing
    def _pacer_loop(self) -> None:
        chunk = int(self.rate * OUT_CHUNK_MS / 1000)
        while not self.closed.is_set():
            time.sleep(0.02)
            with self.lock:
                r = self.resp
                now = self.now_ms()
                if r is not None and not r.finished and r.decode_done and not self.out_q and r.segments:
                    if all(s.done and s.pos >= len(s.pcm) for s in r.segments) and now >= (r.segments[-1].end_ms or 0):
                        self._finish_response(r)
                        continue
                if r is not None and not r.finished and not r.text_mode and r.decode_done and not r.segments \
                        and r.stop is not None and not self.out_q and (time.perf_counter() - r.started_wall) > 1.0:
                    self._finish_response(r)  # produced no speakable text
                    continue
                if not self.out_q:
                    continue
                if self.out_cursor_ms < now:
                    self.out_cursor_ms = now
                while self.out_q and self.out_cursor_ms < now + OUT_LEAD_MS:
                    seg = self.out_q[0]
                    if seg.pos >= len(seg.pcm):
                        if seg.done:
                            self.out_q.popleft()  # finished (or empty after a failed synthesis)
                            continue
                        break  # streaming TTS has not delivered more audio yet
                    if seg.pos == 0:
                        seg.start_ms = self.out_cursor_ms
                        seg.end_ms = seg.start_ms + (len(seg.pcm) * 1000.0 / self.rate if seg.done else _estimate_ms(seg.text))
                        if r is not None:
                            self.emit({"type": "session.output_transcript.delta", "delta": seg.text,
                                       "start_ms": round(seg.start_ms), "end_ms": round(seg.end_ms), "response_id": r.id})
                            if r.first_audio_ms is None:
                                r.first_audio_ms = (time.perf_counter() - r.started_wall) * 1000
                                self.emit({"type": "rush.response", "phase": "first_audio", "response_id": r.id,
                                           "at_ms": round(now), "latency_ms": round(r.first_audio_ms, 1), "voice": r.voice,
                                           "tts": {"engine": "volc" if (r.voice or "").endswith("(Doubao)") else "local",
                                                   "transport": getattr(self.tts.volc, "transport", None) if (r.voice or "").endswith("(Doubao)") else None,
                                                   "ttfb_ms": None if r.tts_ttfb_ms is None else round(r.tts_ttfb_ms, 1)}})
                                self._set_state("speaking", "first_audio")
                    part = seg.pcm[seg.pos: seg.pos + chunk]
                    start = self.out_cursor_ms
                    dur = len(part) * 1000.0 / self.rate
                    self.emit({"type": "session.output_audio.delta", "delta": encode_pcm16(part),
                               "start_ms": round(start), "end_ms": round(start + dur), "response_id": r.id if r else None})
                    f = part.astype(np.float32) / 32768.0
                    ref16 = f if self.rate == SR else resample_poly(f, 2, 3).astype(np.float32)
                    self.out16.write(int(start * 16), ref16)
                    self.out_cursor_ms += dur
                    seg.pos += len(part)
                    if seg.done:
                        seg.end_ms = seg.start_ms + len(seg.pcm) * 1000.0 / self.rate  # true end once fully known
                    if seg.done and seg.pos >= len(seg.pcm):
                        self.out_q.popleft()

    # ================================================================== client commands
    def text_turn(self, text: str) -> None:
        with self.lock:
            if self.resp is not None and not self.resp.finished:
                self._barge_in(int(self.now_ms() // TICK_MS), int(self.now_ms() // TICK_MS), "cancel")
            r = self._new_response("text", None)
            self._set_state("thinking", "text")
            self._launch(r, lambda: self.engine.text_answer(text, cfg=self.decode_cfg, cancel=r.cancel,
                                                            instructions=self.cfg.get("instructions") or ""))

    def commentary(self, content: str) -> None:
        with self.lock:
            r = self._new_response("commentary", None)
            self._set_state("thinking", "commentary")

            def gen():
                yield Token(-1, content)
                yield Stop("eot", content, 0, 0.0)

            self._launch(r, gen)

    def cancel_response(self) -> None:
        with self.lock:
            if self.resp is not None and not self.resp.finished:
                t = int(self.now_ms() // TICK_MS)
                self._barge_in(t, t, "cancel")
