#!/usr/bin/env python3
"""Conversation cases (not a benchmark): drive a live Rush Live session per model at real-time pace and record
what it heard, what it said, and how fast — the way a user experiences it.

Each case = 1 s silence -> spoken clip -> wait for the reply (or a scripted interruption). Rush's own output is
fed back into the mic at -30 dB / 100 ms (residual echo after browser AEC). Writes probe/cases_<stamp>.json/.md.
Usage: python3 tests/cases.py [ws://127.0.0.1:7870] [model ...]
"""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "probe" / "audio"
RATE, CHUNK = 24000, 960
ECHO_GAIN, ECHO_DELAY = 10 ** (-30 / 20), int(0.100 * RATE)

CASES = [  # (id, clip, kind, note)
    ("zh_fact", "zh_beijing", "ask", "北京是中国的首都吗？"),
    ("en_fact", "en_paris", "ask", "What is the capital of France?"),
    ("zh_open", "zh_movie", "ask", "给我推荐一部好看的电影吧"),
    ("zh_intro", "zh_intro", "ask", "你好，请用一句话介绍一下你自己"),
    ("pause", "pause_zh_movie", "ask", "给我推荐一部 [0.7 s 停顿] 好看的电影吧"),
    ("barge_stop", "en_ocean", "interrupt:int_stop", "问海洋趣闻，Rush 开口 1.2 s 后说「等一下，先停一下」"),
    ("backchannel", "zh_intro", "interrupt:bc_en", "Rush 讲话中途「嗯」一声（应继续说）"),
]


def load(name: str) -> np.ndarray:
    w, sr = sf.read(str(SAMPLES / f"{name}.wav"), dtype="float32")
    return resample_poly(w, 3, 2).astype(np.float32)


class Session:
    def __init__(self, url: str, model: str) -> None:
        self.ws = connect(url + "/v1/live/sessions", max_size=None)
        self.ev, self.out = [], np.zeros(RATE * 600, np.float32)
        self.lock = threading.Lock()
        self.sent = 0
        threading.Thread(target=self._recv, daemon=True).start()
        self.ws.send(json.dumps({"type": "session.start", "session": {
            "model": model, "audio": {"format": {"type": "audio/pcm", "rate": RATE}, "output": {"voice": "auto"}},
            "rush": {"telemetry": True}}}))
        while not any(e["type"] in ("session.started", "error") for e in self.ev):
            time.sleep(0.02)
        self.started = next(e for e in self.ev if e["type"] in ("session.started", "error"))
        self.t0 = time.monotonic()

    def _recv(self) -> None:
        try:
            for raw in self.ws:
                e = json.loads(raw)
                if e["type"] == "session.output_audio.delta":
                    pcm = np.frombuffer(base64.b64decode(e["delta"]), "<i2").astype(np.float32) / 32768
                    s = int(e["start_ms"] * RATE / 1000)
                    with self.lock:
                        self.out[s: s + len(pcm)] = pcm[: max(0, len(self.out) - s)]
                    e = {k: v for k, v in e.items() if k != "delta"}
                self.ev.append(e)
        except Exception:
            pass

    def now_ms(self) -> float:
        return self.sent * 1000 / RATE

    def stream(self, x: np.ndarray) -> None:
        rng = np.random.default_rng(self.sent)
        for i in range(0, len(x), CHUNK):
            c = np.pad(x[i: i + CHUNK], (0, max(0, CHUNK - len(x[i: i + CHUNK]))))
            with self.lock:
                lo = self.sent - ECHO_DELAY
                echo = self.out[lo: lo + CHUNK] if lo >= 0 else np.zeros(CHUNK, np.float32)
            mic = c + ECHO_GAIN * echo + rng.standard_normal(CHUNK).astype(np.float32) * 1e-3
            self.ws.send(json.dumps({"type": "session.input_audio.append",
                                     "audio": base64.b64encode(np.clip(mic * 32768, -32768, 32767).astype("<i2").tobytes()).decode()}))
            self.sent += CHUNK
            d = self.t0 + self.sent / RATE - time.monotonic()
            if d > 0:
                time.sleep(d)

    def silence(self, s: float) -> None:
        self.stream(np.zeros(int(s * RATE), np.float32))

    def settle(self, quiet_s: float = 0.6, timeout: float = 25) -> None:
        """Stream silence until Rush is listening with no reply in flight (so cases never bleed into each other)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            states = [e for e in self.ev if e["type"] == "rush.state"]
            if states and states[-1].get("state") == "listening":
                n = len(self.ev)
                self.silence(quiet_s)
                if not any(e["type"] in ("rush.state", "rush.response") for e in self.ev[n:]):
                    return
            else:
                self.silence(0.1)

    def until(self, pred, timeout: float, start: int) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if any(pred(e) for e in self.ev[start:]):
                return True
            self.silence(0.08)
        return False


def other_sessions(url: str) -> int:
    """Live sessions besides ours (e.g. someone using the demo): they share the GPU and inflate latencies."""
    try:
        h = json.loads(urllib.request.urlopen(url.replace("ws://", "http://") + "/health", timeout=3).read())
        return max(0, int(h.get("sessions", 1)) - 1)
    except Exception:
        return -1


def run_model(url: str, model: str) -> list:
    s = Session(url, model)
    if s.started["type"] == "error":
        return [{"model": model, "error": s.started["error"]}]
    rows = []
    for cid, clip, kind, note in CASES:
        s.silence(1.0)
        n0 = len(s.ev)
        speech_start = s.now_ms()
        s.stream(load(clip))
        speech_end = s.now_ms()
        row = {"model": model, "case": cid, "said": note, "other_sessions": other_sessions(url)}
        final = lambda e: ((e["type"] == "rush.response" and e.get("phase") == "done")  # noqa: E731
                           or (e["type"] == "rush.turn" and e.get("phase") == "abandoned" and e.get("cause") == "stop_command"))
        if kind == "ask":
            s.until(final, 30, n0)
        else:
            s.until(lambda e: e["type"] == "rush.state" and e.get("state") == "speaking", 15, n0)
            s.silence(1.2)
            n_int = len(s.ev)
            int_start = s.now_ms()
            s.stream(load(kind.split(":")[1]))
            row["interrupt_at_ms"] = int_start
            s.until(final, 25, n_int)
        s.settle()
        evs = s.ev[n0:]
        pick = lambda t, **kw: [e for e in evs if e["type"] == t and all(e.get(k) == v for k, v in kw.items())]  # noqa: E731
        ends = pick("rush.turn", phase="end")
        fa = pick("rush.response", phase="first_audio")
        done = pick("rush.response", phase="done")
        intr = [e for e in pick("rush.interrupt") if e.get("kind") in ("barge_in", "backchannel")]
        aband = pick("rush.turn", phase="abandoned")
        heard = [e["delta"] for e in pick("session.input_transcript.delta")]
        routed = pick("rush.response", phase="routed")
        replies = [e for e in evs if e["type"] == "rush.response" and e.get("phase") in ("done", "interrupted")]
        # the user's question: the first turn end after the clip finished (earlier ends = premature, during a pause)
        post = [e for e in ends if e["at_ms"] >= speech_end - 200]
        q_end = post[0] if post else (ends[-1] if ends else None)
        q_fa = [e for e in fa if q_end and e["at_ms"] >= q_end["at_ms"] - 5]
        row.update({
            "heard": " / ".join(heard) or None,
            "reply": (replies[-1].get("text") or replies[-1].get("spoken_text")) if replies else None,
            "reply_phase": replies[-1]["phase"] if replies else None,
            "replies": [{"phase": e["phase"], "text": e.get("text") or e.get("spoken_text")} for e in replies],
            "premature_ends": len([e for e in ends if e["at_ms"] < speech_end - 200]),
            "turn_end": {k: q_end.get(k) for k in ("cause", "p_speak", "silence_ms", "decide_ms")} if q_end else None,
            "eou_after_speech_ms": round(q_end["at_ms"] - speech_end) if q_end else None,
            "first_audio_after_turn_end_ms": q_fa[0].get("latency_ms") if q_fa else None,
            "first_audio_after_speech_ms": round(q_fa[0]["at_ms"] - speech_end) if q_fa else None,
            "tts": q_fa[0].get("tts") if q_fa else None,
            "voice": q_fa[0].get("voice") if q_fa else None,
            "decode_tps": done[-1].get("decode_tps") if done else None,
            "route": routed[-1].get("expert") if routed else None,
            "interrupts": [{"kind": e["kind"], "reaction_ms": e.get("reaction_ms"), "duration_ms": e.get("duration_ms"),
                            "coherence": e.get("coherence")} for e in intr],
            "abandoned": [{"cause": e.get("cause"), "transcript": e.get("transcript")} for e in aband],
            "errors": [e["error"] for e in evs if e["type"] == "error"],
        })
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    s.ws.send(json.dumps({"type": "session.close"}))
    time.sleep(0.5)
    return rows


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("ws") else "ws://127.0.0.1:7870"
    models = [a for a in sys.argv[1:] if not a.startswith("ws")] or ["rush-0.3b", "rush-0.8b", "rush-0.3b-edge"]
    stamp = time.strftime("%Y%m%d-%H%M")
    all_rows = []
    for m in models:
        print(f"===== {m}", flush=True)
        all_rows += run_model(url, m)
    out = ROOT / "probe" / f"cases_{stamp}.json"
    out.write_text(json.dumps(all_rows, ensure_ascii=False, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
