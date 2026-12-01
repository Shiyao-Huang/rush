#!/usr/bin/env python3
"""End-to-end GPT-Live protocol test against a running Rush Live server (real-time pace).

Scenario (24 kHz PCM16, -60 dBFS noise floor, Rush's own output fed back as -20 dB / 100 ms echo):
  1 s silence -> "北京是中国的首都吗？" -> wait for the reply to finish
  -> "What is the capital of France?" -> silence
  -> "给我推荐一部好看的电影吧。" -> 0.9 s into Rush speaking, "等一下，先停一下" (barge-in) -> silence
  -> typed text turn (rush.text.append)
Prints a timeline and checks the duplex invariants. Usage: python3 tests/e2e_ws.py [ws://127.0.0.1:7870]
"""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "probe" / "audio"
RATE = 24000
CHUNK = 960  # 40 ms
ECHO_GAIN = 10 ** (-20 / 20)
ECHO_DELAY = int(0.100 * RATE)


def load(name: str) -> np.ndarray:
    w, sr = sf.read(str(SAMPLES / name), dtype="float32")
    return resample_poly(w, RATE // 8000, sr // 8000).astype(np.float32)


class Client:
    def __init__(self, url: str) -> None:
        self.ws = connect(url + "/v1/live/sessions", max_size=None)
        self.events = []
        self.t0 = time.monotonic()
        self.out = np.zeros(RATE * 180, dtype=np.float32)
        self.lock = threading.Lock()
        self.sent = 0

    def recv_loop(self) -> None:
        try:
            for raw in self.ws:
                ev = json.loads(raw)
                ev["_wall"] = time.monotonic() - self.t0
                if ev["type"] == "session.output_audio.delta":
                    pcm = np.frombuffer(base64.b64decode(ev["delta"]), dtype="<i2").astype(np.float32) / 32768
                    s = int(ev["start_ms"] * RATE / 1000)
                    with self.lock:
                        self.out[s: s + len(pcm)] = pcm[: max(0, len(self.out) - s)]
                    ev = {k: v for k, v in ev.items() if k != "delta"}
                self.events.append(ev)
        except Exception:
            pass

    def send(self, obj: dict) -> None:
        self.ws.send(json.dumps(obj, ensure_ascii=False))

    def stream(self, x: np.ndarray) -> None:
        rng = np.random.default_rng(self.sent)
        for i in range(0, len(x), CHUNK):
            c = x[i: i + CHUNK]
            if len(c) < CHUNK:
                c = np.pad(c, (0, CHUNK - len(c)))
            with self.lock:
                lo = self.sent - ECHO_DELAY
                echo = self.out[max(0, lo): max(0, lo) + CHUNK] if lo >= 0 else np.zeros(CHUNK, np.float32)
            mic = c + ECHO_GAIN * echo[:CHUNK] + rng.standard_normal(CHUNK).astype(np.float32) * 1e-3
            pcm = np.clip(mic * 32768, -32768, 32767).astype("<i2")
            self.send({"type": "session.input_audio.append", "audio": base64.b64encode(pcm.tobytes()).decode()})
            self.sent += CHUNK
            target = self.t0_stream + self.sent / RATE
            d = target - time.monotonic()
            if d > 0:
                time.sleep(d)

    def silence(self, s: float) -> None:
        self.stream(np.zeros(int(s * RATE), np.float32))

    def wait_for(self, pred, timeout: float, step: float = 0.2) -> bool:
        """Stream silence until an event *newer than this call* matches (or timeout)."""
        end = time.monotonic() + timeout
        n0 = len(self.events)
        while time.monotonic() < end:
            if any(pred(e) for e in self.events[n0:]):
                return True
            self.silence(step)
        return False


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:7870"
    c = Client(url)
    threading.Thread(target=c.recv_loop, daemon=True).start()
    c.send({"type": "session.start", "event_id": "evt_start", "session": {
        "model": "rush-0.3b", "audio": {"format": {"type": "audio/pcm", "rate": RATE}, "output": {"voice": "auto"}},
        "rush": {"telemetry": True}}})
    while not any(e["type"] in ("session.started", "error") for e in c.events):
        time.sleep(0.05)
    started = next(e for e in c.events if e["type"] in ("session.started", "error"))
    if started["type"] == "error":
        print("start failed:", started)
        return 1
    print("session", started["session"]["id"], "quant", started["session"]["rush"]["stack"]["quant"])
    c.t0_stream = time.monotonic()

    c.silence(1.0)
    c.stream(load("zh_beijing.wav"))
    c.wait_for(lambda e: e["type"] == "rush.response" and e.get("phase") == "done", 12)
    c.silence(0.6)
    c.stream(load("en_paris.wav"))
    c.wait_for(lambda e: e["type"] == "rush.response" and e.get("phase") == "done", 15)
    c.silence(0.6)
    c.stream(load("zh_movie.wav"))
    c.wait_for(lambda e: e["type"] == "rush.state" and e.get("state") == "speaking", 8, step=0.04)
    c.silence(0.9)
    c.stream(load("int_stop.wav"))
    c.wait_for(lambda e: e["type"] == "rush.response" and e.get("phase") in ("done",), 15)
    c.silence(0.8)
    c.send({"type": "rush.text.append", "text": "用一句话介绍一下长城。"})
    c.wait_for(lambda e: e["type"] == "rush.response" and e.get("phase") == "done" and e.get("text", "").find("长城") >= 0, 15)
    c.silence(0.5)
    c.send({"type": "session.close"})
    time.sleep(0.8)

    # ---------------- report
    keep = {"rush.state", "rush.turn", "rush.response", "rush.interrupt", "session.input_transcript.delta",
            "session.output_transcript.delta", "error", "session.closed"}
    print("\n--- timeline (server ms | event)")
    for e in c.events:
        if e["type"] not in keep:
            continue
        brief = {k: v for k, v in e.items() if k not in ("type", "_wall", "decode", "response_id", "turn_id")}
        print(f"{e.get('at_ms', e.get('start_ms', '')):>7} {e['type']:34s} {json.dumps(brief, ensure_ascii=False)[:150]}")
    turns = [e for e in c.events if e["type"] == "rush.turn" and e.get("phase") == "end"]
    fa = [e for e in c.events if e["type"] == "rush.response" and e.get("phase") == "first_audio"]
    bi = [e for e in c.events if e["type"] == "rush.interrupt" and e.get("kind") == "barge_in"]
    errs = [e for e in c.events if e["type"] == "error"]
    ticks = [e for e in c.events if e["type"] == "rush.tick"]
    print("\n--- summary")
    print("turn ends:", [(t["cause"], t["p_speak"], t["silence_ms"], t["decide_ms"]) for t in turns])
    print("first_audio latency ms (from turn end):", [f["latency_ms"] for f in fa])
    print("barge-ins:", [(b["reaction_ms"]) for b in bi])
    if ticks:
        tm = sorted(t["tick_ms"] for t in ticks)
        print(f"tick_ms p50={tm[len(tm) // 2]} p95={tm[int(len(tm) * .95)]} max={tm[-1]} n={len(tm)}")
    stops = [e for e in c.events if e["type"] == "rush.turn" and e.get("cause") == "stop_command"]
    print("stop commands honoured:", [s.get("transcript") for s in stops])
    print("errors:", errs)
    ok = len(turns) >= 3 and len(fa) >= 3 and len(bi) >= 1 and not errs
    print("E2E", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
