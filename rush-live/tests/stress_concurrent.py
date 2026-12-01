#!/usr/bin/env python3
"""Regression for the 2026-11-30 Metal abort ("commit command buffer with uncommitted encoder"): sessions on
DIFFERENT models (separate engines, shared GPU + encoder) talking at the same time, plus a model reload mid-run.

Usage: python3 tests/stress_concurrent.py [ws://127.0.0.1:7870] [rounds]
Pass = server still healthy, every session got replies, no error events.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import Session, load  # noqa: E402

URL = next((a for a in sys.argv[1:] if a.startswith("ws")), "ws://127.0.0.1:7870")
ROUNDS = int(next((a for a in sys.argv[1:] if a.isdigit()), "3"))
HTTP = URL.replace("ws://", "http://")
PLAN = [("rush-0.3b", "zh_beijing"), ("rush-0.8b", "en_paris"), ("rush-0.3b-edge", "zh_movie"), ("rush-0.3b", "zh_intro")]


def worker(model: str, clip: str, out: dict) -> None:
    s = Session(URL, model)
    rec = out.setdefault(f"{model}/{clip}", {"done": 0, "errors": []})
    if s.started["type"] == "error":
        rec["errors"].append(s.started["error"])
        return
    for _ in range(ROUNDS):
        s.silence(0.4)
        n0 = len(s.ev)
        s.stream(load(clip))
        if s.until(lambda e: e["type"] == "rush.response" and e.get("phase") == "done", 20, n0):
            rec["done"] += 1
        s.settle(timeout=10)
    rec["errors"] += [e["error"] for e in s.ev if e["type"] == "error"]
    s.ws.send(json.dumps({"type": "session.close"}))


def reload_mid_run() -> None:
    """The server refuses (409) while any reply is in flight, so retry until a gap; perception ticks of the other
    sessions keep running against the GPU during the load either way."""
    time.sleep(6)
    end = time.time() + 45
    while time.time() < end:
        req = urllib.request.Request(HTTP + "/v1/engine", data=json.dumps({"model": "rush-0.3b-edge", "quant": "w8"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                print(f"reload rush-0.3b-edge while other sessions listen: HTTP {r.status} in {time.time() - t0:.1f}s", flush=True)
                return
        except urllib.error.HTTPError as e:
            if e.code != 409:
                raise
            time.sleep(0.25)
    print("reload never found a gap between replies (not a failure of the GPU gate)", flush=True)


def main() -> None:
    out: dict = {}
    ts = [threading.Thread(target=worker, args=(m, c, out)) for m, c in PLAN] + [threading.Thread(target=reload_mid_run)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    health = json.loads(urllib.request.urlopen(HTTP + "/health", timeout=5).read())
    ok = health["ok"] and all(r["done"] == ROUNDS and not r["errors"] for r in out.values())
    print(json.dumps({"sessions": out, "health": health, "pass": ok}, ensure_ascii=False, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
