#!/usr/bin/env python3
"""Render probe/cases_*.json (tests/cases.py) as a terse markdown case table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def cell(x, n=48):
    s = "—" if x in (None, "", []) else str(x)
    s = s.replace("|", "/").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "probe").glob("cases_*.json"))[-1]
    rows = json.loads(src.read_text())
    out = [f"# Rush Live 案例实测（{src.stem}）", "",
           "真实 WebSocket 会话、实时语速、Rush 自身输出以 −30 dB/100 ms 回灌麦克风（模拟浏览器 AEC 残余回声）。"
           "延迟均在服务端会话时间轴上测得；「说完→出声」= 用户语音结束到 Rush 首包音频下发，不含浏览器播放缓冲。", ""]
    busy = sorted({r["other_sessions"] for r in rows if r.get("other_sessions", 0) > 0})
    if busy:
        n = sum(1 for r in rows if r.get("other_sessions", 0) > 0)
        out += [f"> 有 {n}/{len(rows)} 个案例运行时还有其他实时会话（{busy} 个）共享 GPU，这些行的延迟偏高。", ""]
    models = list(dict.fromkeys(r["model"] for r in rows))
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        out += [f"## {m}", "",
                "| 案例 | 你说 | Rush 听到（中文转写） | Rush 回答 | 轮次结束 | 说完→判定 | 判定→首音 | 说完→出声 | TTS 首包 | 打断/附和 |",
                "|---|---|---|---|---|---:|---:|---:|---:|---|"]
        for r in rs:
            te = r.get("turn_end") or {}
            end = f"{te.get('cause')} P={te.get('p_speak')}" if te else "—"
            if r.get("premature_ends"):
                end += f"; 停顿处先判结束×{r['premature_ends']}"
            if r.get("abandoned"):
                end += "; " + ", ".join(a["cause"] for a in r["abandoned"])
            ints = ", ".join(f"{i['kind']} {i.get('reaction_ms') or i.get('duration_ms')}ms" for i in r.get("interrupts", [])) or "—"
            tts = r.get("tts") or {}
            reply = r.get("reply")
            if r.get("route"):
                reply = f"[{r['route']}] {reply}"
            if r.get("reply_phase") == "interrupted":
                reply = f"（被打断，已说出）{reply}"
            out.append(f"| {r['case']} | {cell(r['said'], 30)} | {cell(r.get('heard'), 26)} | {cell(reply, 60)} | {cell(end, 30)} | "
                       f"{cell(r.get('eou_after_speech_ms'))} | {cell(r.get('first_audio_after_turn_end_ms'))} | "
                       f"{cell(r.get('first_audio_after_speech_ms'))} | {cell(tts.get('ttfb_ms'))} {cell(tts.get('engine'))} | {cell(ints, 40)} |")
        out.append("")
    dst = src.with_suffix(".md")
    dst.write_text("\n".join(out), encoding="utf-8")
    print(dst)


if __name__ == "__main__":
    main()
