#!/usr/bin/env python3
"""GPT-Live protocol conformance against a running Rush Live server (strictness + error envelopes)."""
from __future__ import annotations

import base64
import json
import sys
import time

import numpy as np
from websockets.sync.client import connect

URL = (sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:7870") + "/v1/live/sessions"
OK = True


def check(name: str, cond: bool, detail: object = "") -> None:
    global OK
    OK &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if not cond else ""))


def first_event(session: dict, event_id: str = "e1") -> dict:
    with connect(URL) as ws:
        ws.send(json.dumps({"type": "session.start", "event_id": event_id, "session": session}))
        return json.loads(ws.recv(timeout=10))


def recv_until(ws, pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        ev = json.loads(ws.recv(timeout=max(0.05, end - time.monotonic())))
        if pred(ev):
            return ev
    return None


def main() -> int:
    base = {"model": "rush-0.3b"}
    e = first_event({**base, "temperature": 0.7})
    check("unknown session key rejected", e["type"] == "error" and e["error"]["code"] == "unknown_parameter"
          and e["error"]["param"] == "session.temperature" and e["error"]["client_event_id"] == "e1", e)
    e = first_event({"audio": {}})
    check("model required", e["type"] == "error" and e["error"]["code"] == "missing_required_parameter", e)
    e = first_event({"model": "gpt-live-1"})
    check("unknown model", e["type"] == "error" and e["error"]["code"] == "model_not_found", e)
    e = first_event({**base, "instructions": "Be concise."})
    check("instructions unsupported (fixed training prompt)", e["type"] == "error" and e["error"]["code"] == "unsupported_parameter", e)
    e = first_event({**base, "audio": {"format": {"type": "audio/pcm", "rate": 44100}}})
    check("bad rate rejected", e["type"] == "error" and e["error"]["param"] == "session.audio.format.rate", e)
    e = first_event({**base, "delegation": {"type": "responses"}})
    check("responses delegation unsupported", e["type"] == "error" and e["error"]["code"] == "unsupported_parameter", e)
    e = first_event({**base, "rush": {"endpointing": {"eou_threshold": 1.5}}})
    check("rush range validated", e["type"] == "error" and e["error"]["code"] == "invalid_value", e)

    with connect(URL) as ws:
        ws.send(json.dumps({"type": "rush.text.append", "text": "hi"}))
        ev = json.loads(ws.recv(timeout=10))
        check("first event must be session.start", ev["type"] == "error" and ev["error"]["code"] == "invalid_event", ev)

    with connect(URL) as ws:
        ws.send(json.dumps({"type": "session.start", "session": {**base, "audio": {"format": {"type": "audio/pcm", "rate": 16000}}}}))
        st = json.loads(ws.recv(timeout=10))
        check("session.started shape", st["type"] == "session.started" and st["session"]["id"].startswith("sess_")
              and st["session"]["audio"]["format"]["rate"] == 16000 and st["session"]["delegation"] == {"type": "client"}
              and "stack" in st["session"]["rush"], st)
        ws.send(json.dumps({"type": "session.input_audio.append", "event_id": "a1", "audio": base64.b64encode(b"\x00").decode()}))
        ev = recv_until(ws, lambda x: x["type"] == "error")
        check("odd-length PCM rejected", ev and ev["error"]["code"] == "invalid_audio" and ev["error"]["client_event_id"] == "a1", ev)
        ws.send(json.dumps({"type": "session.instructions.append", "event_id": "i1", "content": "x", "delegation_id": None}))
        ev = recv_until(ws, lambda x: x["type"] == "error")
        check("instructions.append unsupported", ev and ev["error"]["code"] == "unsupported_command", ev)
        ws.send(json.dumps({"type": "session.input_audio.mute"}))
        check("mute ack", recv_until(ws, lambda x: x["type"] == "session.input_audio.muted") is not None)
        ws.send(json.dumps({"type": "session.input_audio.unmute"}))
        check("unmute ack", recv_until(ws, lambda x: x["type"] == "session.input_audio.unmuted") is not None)
        ws.send(json.dumps({"type": "session.update", "session": {"rush": {"barge_in": {"min_ms": 640}}}}))
        ev = recv_until(ws, lambda x: x["type"] in ("session.updated", "error"))
        check("session.update applies rush.barge_in", ev and ev["type"] == "session.updated"
              and ev["session"]["rush"]["barge_in"]["min_ms"] == 640, ev)
        ws.send(json.dumps({"type": "session.update", "session": {"model": "x"}}))
        ev = recv_until(ws, lambda x: x["type"] == "error")
        check("session.update cannot change model", ev and ev["error"]["code"] == "unknown_parameter", ev)
        silence = np.zeros(1600, dtype="<i2").tobytes()
        for _ in range(10):
            ws.send(json.dumps({"type": "session.input_audio.append", "audio": base64.b64encode(silence).decode()}))
        ws.send(json.dumps({"type": "session.commentary.append", "content": "你好，我是 Rush。", "delegation_id": None}))
        check("commentary appended", recv_until(ws, lambda x: x["type"] == "session.commentary.appended") is not None)
        ev = recv_until(ws, lambda x: x["type"] == "session.output_audio.delta", timeout=8)
        check("commentary is spoken (output_audio.delta with timeline)", ev is not None and ev["end_ms"] > ev["start_ms"], ev)
        ws.send(json.dumps({"type": "session.close"}))
        ev = recv_until(ws, lambda x: x["type"] == "session.closed", timeout=5)
        check("session.closed with reason", ev is not None and ev["reason"] == "close_requested", ev)
    print("PROTOCOL", "PASS" if OK else "FAIL")
    return 0 if OK else 1


if __name__ == "__main__":
    raise SystemExit(main())
