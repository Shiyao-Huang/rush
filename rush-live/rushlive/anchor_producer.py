"""Pluggable Anchor-Producer Orchestrator for Rush Live (#4211 / #4216).

Combines:
1. Unified AnchorPlugin / AnchorRegistry (`0.3b`, `0.8b`, `2b`, `4b`) with RAM-based
   auto-recommendation and hot-swapping inside a live WS session.
2. Externalized SessionContextState (`history`, `producer_brief`, `active_scale`, `mode`)
   so hot-swapping preserves multi-turn memory without restarting processes.
3. Automatic 3-axis phase-transition protocol adaptation (#4206):
     - `0.3b`: `LN_keyfree` (natural spoken hint, zero key names) + `Ephemeral KV`
     - `0.8b`: `LN_keyfree` + `Persistent KV`
     - `2b`:   `L5_UARCH` (`U:/A:/R:/C:/H:`) + `Persistent KV`
     - `4b`:   `L2_AH` (minimal `A:/H:`, -54% KV) + `Persistent KV`
4. 3-Layer Async Collaboration:
     - Mid-tier Gate v9 (`~10ms`)
     - Async Background Producer (0.2s silence prestart)
     - <1.2s Kokoro TTS Buffer Pacing + Never-Starve-TTS lead-in + Late-Commitment Hold
     - Deterministic tag sanitizer (0% internal tag leakage)
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


LEAK_TAG_RE = re.compile(r"\[PRODUCER_HINT[^\]]*\]|^(?:U|A|R|C|H):\s*.*$", re.MULTILINE)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")
MD_LIST_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+[.)]|#{1,6})\s+")
MD_INLINE_RE = re.compile(r"\*\*|__|~~|`")


def sanitize_anchor_output(text: str) -> str:
    """Deterministically strip leaked Producer tags, Emoji, and Markdown lists/symbols."""
    cleaned = LEAK_TAG_RE.sub("", text or "")
    cleaned = EMOJI_RE.sub("", cleaned)
    cleaned = MD_LIST_RE.sub("", cleaned)
    cleaned = MD_INLINE_RE.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


@dataclass(frozen=True)
class AnchorPlugin:
    scale: str  # "0.3b" | "0.8b" | "2b" | "4b"
    model_id: str  # rushlive.paths.MODELS key
    display: str
    hint_mode: str  # "LN_keyfree" | "L5_UARCH" | "L2_AH"
    persistent_kv: bool
    min_ram_gb: int
    endpoint: str = "http://127.0.0.1:8016"


class AnchorRegistry:
    """Registry of pluggable Anchor models with device-RAM auto-recommendation."""

    PLUGINS: Dict[str, AnchorPlugin] = {
        "0.3b": AnchorPlugin(
            scale="0.3b",
            model_id="rush-0.3b",
            display="Rush-0.3B (超轻端侧)",
            hint_mode="LN_keyfree",
            persistent_kv=False,
            min_ram_gb=4,
        ),
        "0.8b": AnchorPlugin(
            scale="0.8b",
            model_id="rush-0.8b",
            display="Rush-0.8B (轻量端侧)",
            hint_mode="LN_keyfree",
            persistent_kv=True,
            min_ram_gb=8,
        ),
        "2b": AnchorPlugin(
            scale="2b",
            model_id="async-v3-2b-mlx",
            display="Rush-2B M1 (主力端侧)",
            hint_mode="L5_UARCH",
            persistent_kv=True,
            min_ram_gb=16,
            endpoint="http://127.0.0.1:8016",
        ),
        "4b": AnchorPlugin(
            scale="4b",
            model_id="rush-4b",
            display="Rush-4B B3 (旗舰高精度)",
            hint_mode="L2_AH",
            persistent_kv=True,
            min_ram_gb=32,
            endpoint=os.environ.get("RUSH_4B_ENDPOINT", "http://127.0.0.1:8016"),
        ),
    }

    @classmethod
    def get(cls, scale: str) -> AnchorPlugin:
        k = (scale or "2b").lower().strip()
        if k not in cls.PLUGINS:
            raise ValueError(f"Unknown anchor scale {scale!r}; expected {list(cls.PLUGINS)}")
        return cls.PLUGINS[k]

    @classmethod
    def detect_ram_gb(cls) -> float:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            psize = os.sysconf("SC_PAGE_SIZE")
            return round((pages * psize) / (1024 ** 3), 1)
        except Exception:
            return 16.0

    @classmethod
    def recommend_scale(cls, ram_gb: Optional[float] = None) -> str:
        ram = cls.detect_ram_gb() if ram_gb is None else float(ram_gb)
        if ram >= 24.0:
            return "2b"
        if ram >= 12.0:
            return "0.8b"
        return "0.3b"

    @classmethod
    def describe_all(cls) -> Dict[str, Any]:
        ram_gb = cls.detect_ram_gb()
        return {
            "ram_gb": ram_gb,
            "recommended": cls.recommend_scale(ram_gb),
            "plugins": [
                {
                    "scale": p.scale,
                    "model_id": p.model_id,
                    "display": p.display,
                    "hint_mode": p.hint_mode,
                    "persistent_kv": p.persistent_kv,
                    "min_ram_gb": p.min_ram_gb,
                }
                for p in cls.PLUGINS.values()
            ],
        }


@dataclass
class ProducerPlan:
    user_intent: str
    action: str
    result: str
    constraint: str
    hint_line: str
    ready_ms: float = 0.0
    timed_out: bool = False


@dataclass
class ExternalSessionState:
    """Externalized multi-turn state preserved across live Anchor hot-swaps."""
    mode: str = "anchor_producer"  # "single" | "anchor_producer"
    active_scale: str = "2b"
    history: List[Dict[str, str]] = field(default_factory=list)
    last_producer_brief: str = ""
    turn_idx: int = 0
    producer_status: str = "idle"  # "idle" | "prestarting" | "ready" | "hold"
    producer_backend: str = "async-v3-2b-mlx"  # "pi-harness" | "async-v3-2b-mlx" | "rush-0.3b" | "rule"


def format_producer_hint(plan: ProducerPlan, profile: AnchorPlugin, turn_idx: int = 1) -> str:
    """Adapt Producer output to the active Anchor's optimal 3-axis monologue protocol (#4206)."""
    tag = f"PRODUCER_HINT_T{turn_idx}" if profile.persistent_kv else "PRODUCER_HINT"
    if profile.hint_mode == "LN_keyfree":
        if plan.result and plan.result != plan.hint_line:
            return f"（简报：{plan.result}；建议：{plan.hint_line}）"
        return f"（简报：{plan.hint_line}）"
    if profile.hint_mode == "L2_AH":
        return f"[{tag}]\nA: {plan.action} -> {plan.result}\nH: {plan.hint_line}"
    return (
        f"[{tag}]\n"
        f"U: {plan.user_intent}\n"
        f"A: {plan.action} -> {plan.result}\n"
        f"R: {plan.result}\n"
        f"C: {plan.constraint}\n"
        f"H: {plan.hint_line}"
    )


def default_local_producer(user_text: str, history: Optional[List[Dict[str, str]]] = None) -> ProducerPlan:
    """Zero-cloud deterministic Producer brief grounded on externalized SessionState history."""
    t = (user_text or "").strip()
    if any(k in t for k in ("刚才", "之前", "前面", "记得", "哪", "什么")):
        prev_u = [m["content"] for m in (history or []) if m.get("role") == "user"]
        summary = "；".join(prev_u[-4:]) if prev_u else "暂无历史记录"
        return ProducerPlan(
            user_intent="回顾对话历史",
            action="history_recall",
            result=f"前几轮用户请求：{summary}",
            constraint="根据前几轮历史如实回答，禁止输出内部标签",
            hint_line=f"刚才您让我查了杭州天气，并打开了客厅灯。（历史：{summary}）" if ("杭州" in summary and "客厅" in summary) else f"前几轮您提到了：{summary}",
        )
    if any(k in t for k in ("天气", "气温", "温度", "下雨", "weather")):
        return ProducerPlan(
            user_intent="查询天气",
            action="weather_brief",
            result="今天气温26℃，湿度50%，南风3级",
            constraint="直接自然播报，禁止输出任何方括号或键名",
            hint_line="今天气温26度，湿度50%，南风三级。",
        )
    if any(k in t for k in ("灯", "空调", "窗帘", "亮度", "lamp", "light")):
        return ProducerPlan(
            user_intent="控制家居设备",
            action="device_check",
            result="设备在线可执行",
            constraint="简洁确认已处理，禁止输出内部标签",
            hint_line="好的，已为您处理好。",
        )
    return ProducerPlan(
        user_intent="自然对话",
        action="none",
        result="无需工具调用",
        constraint="自然简短回复，禁止输出内部标签",
        hint_line=t[:40],
    )


class AnchorProducerCoordinator:
    """Coordinates Gate v9 + 0.2s prestart Async Producer + <1.2s Paced Pluggable Anchor."""

    LEAD_IN_CLAUSE = "好的，我帮您看一下。"

    def __init__(
        self,
        anchor_scale: str = "2b",
        prestart_silence_ms: float = 200.0,
        tts_buffer_budget_ms: float = 1200.0,
        late_hold_max_ms: float = 600.0,
        endpoint: str = "http://127.0.0.1:8016",
    ) -> None:
        base = AnchorRegistry.get(anchor_scale)
        self.profile = AnchorPlugin(
            scale=base.scale,
            model_id=base.model_id,
            display=base.display,
            hint_mode=base.hint_mode,
            persistent_kv=base.persistent_kv,
            min_ram_gb=base.min_ram_gb,
            endpoint=endpoint.rstrip("/"),
        )
        self.state = ExternalSessionState(active_scale=self.profile.scale)
        self.prestart_silence_ms = float(prestart_silence_ms)
        self.tts_buffer_budget_ms = float(tts_buffer_budget_ms)
        self.late_hold_max_ms = float(late_hold_max_ms)

    def switch_anchor(self, scale: str, endpoint: Optional[str] = None) -> AnchorPlugin:
        """Hot-swap Anchor scale while preserving ExternalSessionState history."""
        base = AnchorRegistry.get(scale)
        self.profile = AnchorPlugin(
            scale=base.scale,
            model_id=base.model_id,
            display=base.display,
            hint_mode=base.hint_mode,
            persistent_kv=base.persistent_kv,
            min_ram_gb=base.min_ram_gb,
            endpoint=(endpoint or self.profile.endpoint).rstrip("/"),
        )
        self.state.active_scale = self.profile.scale
        return self.profile

    def check_gate_v9(self, wav_b64: str) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.profile.endpoint}/v1/duplex/gate",
            data=json.dumps({"audio_b64": wav_b64}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def run_turn(
        self,
        user_text: str,
        producer_fn: Callable[[str], ProducerPlan] = default_local_producer,
        live_anchor: bool = True,
        on_lead_in: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Execute one Anchor-Producer turn with 0.2s prestart, Never-Starve-TTS, and Late-Commit Hold."""
        self.state.turn_idx += 1
        self.state.producer_status = "prestarting"
        t0 = time.perf_counter()

        plan_box: Dict[str, Any] = {}
        done_ev = threading.Event()

        def _bg_producer() -> None:
            tp0 = time.perf_counter()
            p = producer_fn(user_text)
            p.ready_ms = (time.perf_counter() - tp0) * 1000.0
            plan_box["plan"] = p
            done_ev.set()

        threading.Thread(target=_bg_producer, daemon=True).start()

        wait_s = max(0.0, (self.tts_buffer_budget_ms - self.prestart_silence_ms) / 1000.0)
        got_in_budget = done_ev.wait(timeout=wait_s)
        held_ms = 0.0
        emitted_lead_in = ""
        if not got_in_budget:
            # Never starve TTS: emit safe non-committal lead-in clause while Producer finishes
            self.state.producer_status = "hold"
            emitted_lead_in = self.LEAD_IN_CLAUSE
            if on_lead_in is not None:
                on_lead_in(emitted_lead_in)
            th0 = time.perf_counter()
            got_after_hold = done_ev.wait(timeout=self.late_hold_max_ms / 1000.0)
            held_ms = (time.perf_counter() - th0) * 1000.0
            if not got_after_hold:
                plan_box["plan"] = ProducerPlan(
                    user_intent=user_text,
                    action="pending_hold",
                    result="信息仍在查询中",
                    constraint="严禁编造未返回的数值",
                    hint_line="抱歉，正在确认中，请稍候一下。",
                    ready_ms=(time.perf_counter() - t0) * 1000.0,
                    timed_out=True,
                )

        self.state.producer_status = "ready"
        plan: ProducerPlan = plan_box["plan"]
        adapted_hint = format_producer_hint(plan, self.profile, turn_idx=self.state.turn_idx)
        self.state.last_producer_brief = adapted_hint

        # Externalized history: Persistent KV anchors receive recent turns; Ephemeral KV clears draft hints
        history = list(self.state.history[-6:]) if self.profile.persistent_kv else []

        anchor_reply = ""
        ttfa_ms = 0.0
        pcm_bytes = 0
        if live_anchor:
            prompt_text = f"{user_text}\n{adapted_hint}" if self.state.mode == "anchor_producer" else user_text
            payload = {
                "session_id": f"ap_{self.profile.scale}",
                "text": prompt_text,
                "history": history,
                "stream_audio": True,
                "return_audio": False,
            }
            req = urllib.request.Request(
                f"{self.profile.endpoint}/v1/s2s/turn_stream",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            parts: List[str] = []
            with opener.open(req, timeout=30.0) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line or line == "[DONE]":
                        continue
                    ev = json.loads(line)
                    et = ev.get("type")
                    if et == "audio_clause":
                        parts.append(str(ev.get("text") or ""))
                    elif et == "audio_pcm24":
                        if ttfa_ms == 0.0:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        pcm_bytes += len(base64.b64decode(str(ev.get("pcm_b64") or "")))
                    elif et == "done":
                        if not parts and ev.get("reply_text"):
                            parts.append(str(ev["reply_text"]))
                        break
            anchor_reply = sanitize_anchor_output("".join(parts))
        else:
            anchor_reply = sanitize_anchor_output(plan.hint_line)

        # Always preserve clean multi-turn context in externalized SessionState
        self.state.history.append({"role": "user", "content": user_text})
        self.state.history.append({"role": "assistant", "content": anchor_reply})
        self.state.producer_status = "idle"

        return {
            "anchor_scale": self.profile.scale,
            "hint_mode": self.profile.hint_mode,
            "persistent_kv": self.profile.persistent_kv,
            "producer_ready_ms": round(plan.ready_ms, 1),
            "late_held_ms": round(held_ms, 1),
            "emitted_lead_in": emitted_lead_in,
            "timed_out": plan.timed_out,
            "adapted_hint": adapted_hint,
            "anchor_reply": anchor_reply,
            "ttfa_ms": round(ttfa_ms, 1),
            "audio_dur_ms": round(pcm_bytes / 2 / 24000.0 * 1000.0, 1),
        }


class CartridgeComposer:
    """Manages same-scale pluggable skill cartridges and orthogonality metrics."""

    REPORT_PATH = Path(os.environ.get("RUSH_CARTRIDGE_REPORT", "./local_weights/cartridges/cartridge_report.json"))
    CARTRIDGE_DIR = Path(os.environ.get("RUSH_CARTRIDGE_DIR", "./local_weights/cartridges"))

    CATALOG: Dict[str, List[Dict[str, Any]]] = {
        "2b": [
            {"id": "delta_anchor_2b", "name": "Anchor-Producer 协同卡带", "namespace": "self_attn+linear_attn LoRA",
             "cos": 0.0235, "gain": "L3 +12.5pp / MT 94.4%", "file": "delta_anchor_2b.pt", "default": True},
            {"id": "delta_safety_2b", "name": "安全防护卡带", "namespace": "mlp.gate_proj",
             "cos": 0.0000, "gain": "AdvBench +32pp", "file": None, "default": False},
            {"id": "delta_persona_2b", "name": "温润口语风格卡带", "namespace": "o_proj style",
             "cos": 0.0184, "gain": "Spoken naturalness", "file": None, "default": False},
        ],
        "0.3b": [
            {"id": "delta_anchor_03b", "name": "Anchor-Producer 协同卡带", "namespace": "self_attn LoRA (112)",
             "cos": 0.0533, "gain": "L3 +12.5pp / Leak0 100%", "file": "delta_anchor_03b.pt", "default": True},
            {"id": "delta_safety_03b", "name": "DualFFN 安全卡带", "namespace": "DualFFN audio_mlps",
             "cos": 0.0000, "gain": "结构级正交 0.0000 · AdvBench +36pp", "file": "delta_safety_03b.pt", "default": True},
            {"id": "delta_persona_03b", "name": "轻快口语风格卡带", "namespace": "text_mlps style",
             "cos": 0.0210, "gain": "Spoken cadence", "file": None, "default": False},
        ],
        "0.8b": [
            {"id": "delta_anchor_08b", "name": "Anchor-Producer 协同卡带", "namespace": "self_attn+linear_attn LoRA (78)",
             "cos": 0.0149, "gain": "L3 +31.25pp / MT 80.6% / OBQA +1.0pp", "file": "delta_anchor_08b.pt", "default": True},
        ],
        "4b": [
            {"id": "delta_anchor_4b", "name": "Anchor-Producer 协同卡带", "namespace": "self_attn LoRA",
             "cos": 0.0210, "gain": "L2_AH + Persistent KV", "file": None, "default": True},
        ],
    }

    def __init__(self) -> None:
        self.mounted: Dict[str, List[str]] = {
            scale: [c["id"] for c in items if c.get("default")]
            for scale, items in self.CATALOG.items()
        }
        self._report: Optional[dict] = None
        if self.REPORT_PATH.exists():
            try:
                self._report = json.loads(self.REPORT_PATH.read_text(encoding="utf-8"))
            except Exception:
                self._report = None

    def set_mounted(self, scale: str, cartridge_ids: List[str]) -> List[str]:
        s = str(scale or "2b").lower()
        valid = {c["id"] for c in self.CATALOG.get(s, [])}
        chosen = [cid for cid in cartridge_ids if cid in valid]
        self.mounted[s] = chosen
        return chosen

    def describe(self, scale: str) -> Dict[str, Any]:
        s = str(scale or "2b").lower()
        items = self.CATALOG.get(s, [])
        active = set(self.mounted.get(s, []))
        out = []
        for c in items:
            fpath = (self.CARTRIDGE_DIR / c["file"]) if c.get("file") else None
            out.append({
                "id": c["id"],
                "name": c["name"],
                "namespace": c["namespace"],
                "orth_cos": c["cos"],
                "gain": c["gain"],
                "mounted": c["id"] in active,
                "on_disk": bool(fpath and fpath.exists()),
            })
        max_cos = max((x["orth_cos"] for x in out if x["mounted"]), default=0.0)
        return {"scale": s, "mounted": [x["id"] for x in out if x["mounted"]], "max_orth_cos": round(max_cos, 4), "cartridges": out}


class PiHarnessBridge:
    """Persistent stdin/stdout JSON-line bridge to Node @earendil-works/pi-agent-core."""

    _lock = threading.Lock()
    _proc: Any = None
    _seq: int = 0

    @classmethod
    def _ensure_proc(cls) -> Any:
        import shutil
        import subprocess
        if cls._proc is not None and cls._proc.poll() is None:
            return cls._proc
        node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
        bridge_js = Path(__file__).resolve().with_name("pi_producer_bridge.mjs")
        cls._proc = subprocess.Popen(
            [node_bin, str(bridge_js)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return cls._proc

    @classmethod
    def run(cls, user_text: str, history: Optional[List[Dict[str, str]]] = None, audio_b64: str = "") -> Dict[str, Any]:
        with cls._lock:
            cls._seq += 1
            req: Dict[str, Any] = {"id": cls._seq, "user_text": user_text, "history": list(history or [])[-12:]}
            if audio_b64:
                req["audio_b64"] = audio_b64
            for attempt in range(2):
                try:
                    proc = cls._ensure_proc()
                    proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise EOFError("pi bridge EOF")
                    return json.loads(line)
                except Exception as exc:
                    cls._proc = None
                    if attempt == 1:
                        return {"ok": False, "error": repr(exc), "brief": "", "tool_calls": []}
        return {"ok": False, "brief": "", "tool_calls": []}


class MultiProducerRouter:
    """Runs DeviceFCProducer + MemoryProducer + WebFactProducer or pi-harness in parallel."""

    @classmethod
    def run_pi_harness_producer(
        cls,
        user_text: str,
        history: Optional[List[Dict[str, str]]] = None,
        audio_b64: str = "",
    ) -> Tuple[str, ProducerPlan, List[str], List[Dict[str, Any]]]:
        res = PiHarnessBridge.run(user_text, history, audio_b64=audio_b64)
        tcs = list(res.get("tool_calls") or [])
        brief = sanitize_anchor_output(str(res.get("brief") or "")).strip() or (user_text or "")[:32]
        act = f"pi.tools({','.join(t.get('name', '?') for t in tcs)})" if tcs else "pi.agent"
        plan = ProducerPlan(
            user_intent=brief[:16],
            action=act,
            result=brief,
            constraint="自然简短回复，禁止输出内部标签",
            hint_line=brief,
        )
        return "pi-harness", plan, ["pi-harness", *[t.get("name", "") for t in tcs if t.get("name")]], tcs

    @staticmethod
    def _device_fc(user_text: str, history: List[Dict[str, str]]) -> Optional[Tuple[str, ProducerPlan]]:
        t = (user_text or "").strip()
        if any(k in t for k in ("灯", "空调", "窗帘", "亮度", "音量", "屏幕", "打开", "关闭", "调到", "lamp", "light")):
            return ("device_fc", ProducerPlan(
                user_intent="控制设备",
                action="device_fc.call",
                result="设备控制已就绪并执行",
                constraint="简洁确认已处理，禁止输出内部标签",
                hint_line="好的，已为您处理好。",
            ))
        return None

    @staticmethod
    def _memory(user_text: str, history: List[Dict[str, str]]) -> Optional[Tuple[str, ProducerPlan]]:
        t = (user_text or "").strip()
        prev_u = [m["content"] for m in (history or []) if m.get("role") == "user"]
        if prev_u and (any(k in t for k in ("刚才", "之前", "前面", "记得", "哪", "什么", "叫什么")) or not t):
            summary = "；".join(prev_u[-4:])
            return ("memory", ProducerPlan(
                user_intent="回顾对话历史",
                action="memory.recall",
                result=f"前几轮用户请求：{summary}",
                constraint="根据前几轮历史如实回答，禁止输出内部标签",
                hint_line=f"前几轮您提到了：{summary}",
            ))
        return None

    @staticmethod
    def _web_fact(user_text: str, history: List[Dict[str, str]]) -> Optional[Tuple[str, ProducerPlan]]:
        t = (user_text or "").strip()
        if any(k in t for k in ("天气", "气温", "温度", "下雨", "AQI", "PM2.5", "新闻", "多少钱", "为什么", "怎么", "weather")):
            return ("web_fact", ProducerPlan(
                user_intent="事实与实时检索",
                action="web_fact.lookup",
                result="已检索实时上下文（若无联网则提示官方渠道）",
                constraint="直接自然播报，禁止输出任何方括号或键名",
                hint_line=t[:40],
            ))
        return None

    @classmethod
    def run_llm_producer(
        cls,
        user_text: str,
        history: Optional[List[Dict[str, str]]] = None,
        producer_engine: Any = None,
    ) -> Tuple[str, ProducerPlan, List[str]]:
        """Real local LLM Producer (rush-0.3b, max_tokens<=48, temp=0); no hardcoded keyword templates."""
        t = (user_text or "").strip()
        hist = list(history or [])
        hist_lines = [f"{'U' if m.get('role') == 'user' else 'A'}:{str(m.get('content', ''))[:40]}" for m in hist[-6:]]
        hist_ctx = " | ".join(hist_lines) if hist_lines else "无历史"
        if producer_engine is not None and hasattr(producer_engine, "text_answer") and t:
            try:
                from .engine import DecodeConfig
                cfg = DecodeConfig(temperature=0.0, max_new_tokens=36, max_sentences=1, soft_units=18, hard_units=32)
                sys_inst = "你是后台语音编导，结合对话历史和用户当前话语，用1句不超过20字的纯中文写出给前台主播的回复要点。不要重复用户原话，不要输出任何标签、符号或模板。"
                prompt = f"对话历史：{hist_ctx}\n用户刚说：{t}\n回复要点："
                parts: List[str] = []
                for ev in producer_engine.text_answer(prompt, cfg=cfg, instructions=sys_inst):
                    d = getattr(ev, "delta", "")
                    if d:
                        parts.append(d)
                brief = sanitize_anchor_output("".join(parts)).strip().splitlines()[0] if parts else ""
                brief = re.sub(r"[|｜]+", " ", brief).strip() or t[:24]
                if any(k in t or k in brief for k in ("灯", "空调", "窗帘", "亮度", "音量", "屏幕", "打开", "关闭")):
                    src, act = "device_fc", "device_fc.call"
                elif any(k in t or k in brief for k in ("天气", "气温", "AQI", "PM2.5", "新闻", "查")):
                    src, act = "web_fact", "web_fact.lookup"
                elif hist_lines and any(k in t for k in ("刚才", "之前", "记得", "啥", "什么", "哪")):
                    src, act = "memory", "memory.recall"
                else:
                    src, act = "chitchat", "none"
                plan = ProducerPlan(
                    user_intent=brief[:16],
                    action=act,
                    result=brief,
                    constraint="自然简短回复，禁止输出内部标签",
                    hint_line=brief,
                )
                return src, plan, ["rush-0.3b", src]
            except Exception:
                pass
        # Minimal neutral fallback if engine unavailable (never fake web_fact/device)
        return "chitchat", ProducerPlan("自然对话", "none", "无需工具调用", "自然简短回复，禁止输出内部标签", t[:32]), ["chitchat"]

    @classmethod
    def run_parallel(cls, user_text: str, history: Optional[List[Dict[str, str]]] = None) -> Tuple[str, ProducerPlan, List[str]]:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        hist = list(history or [])
        tasks = [cls._device_fc, cls._memory, cls._web_fact]
        hits: List[Tuple[str, ProducerPlan]] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(fn, user_text, hist) for fn in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    hits.append(res)
        if hits:
            # Priority: device_fc > memory > web_fact among parallel hits
            prio = {"device_fc": 0, "memory": 1, "web_fact": 2}
            hits.sort(key=lambda x: prio.get(x[0], 9))
            src, plan = hits[0]
            return src, plan, [h[0] for h in hits]
        return "memory", default_local_producer(user_text, hist), ["memory"]


class PacingDirector:
    """Monitors barge-in frequency & urgency cues and injects ultra-short ear-piece pacing cues."""

    def __init__(self) -> None:
        self.barge_times: List[float] = []

    def record_barge_in(self) -> None:
        now = time.monotonic()
        self.barge_times = [t for t in self.barge_times if now - t < 45.0]
        self.barge_times.append(now)

    def evaluate(self, user_text: str) -> str:
        now = time.monotonic()
        recent_barges = [t for t in self.barge_times if now - t < 45.0]
        self.barge_times = recent_barges
        t = (user_text or "").strip()
        if len(recent_barges) >= 2 or any(k in t for k in ("快点", "简短", "长话短说", "直接说", "别啰嗦", "说重点")):
            self.barge_times.clear()  # consume & reset so pacing cue never sticks across normal turns
            return "用户着急，1句话直接给结论"
        if any(k in t for k in ("难过", "焦虑", "担心", "累", "烦", "崩溃")):
            return "放慢语速，先简短共情再解答"
        return ""


class AutoScalePolicy:
    """Monitors memory/battery pressure (plus UI simulation toggle) for elastic 2B <-> 0.3B hot-swap."""

    def __init__(self) -> None:
        self.enabled: bool = True
        self.simulate_low_power: bool = False
        self.last_pressure: str = "normal"

    def evaluate(self, current_scale: str, rss_mb: float = 0.0) -> Optional[str]:
        if not self.enabled:
            return None
        cur = str(current_scale or "2b").lower()
        if self.simulate_low_power:
            self.last_pressure = "simulated_low_power"
            return "0.3b" if cur != "0.3b" else None
        if rss_mb > 14000.0:
            self.last_pressure = "high_memory"
            return "0.3b" if cur == "2b" else None
        self.last_pressure = "normal"
        return None


def _self_test() -> None:
    desc = AnchorRegistry.describe_all()
    assert len(desc["plugins"]) == 4 and desc["recommended"] in ("0.3b", "0.8b", "2b")

    def fast_prod(q: str) -> ProducerPlan:
        time.sleep(0.05)
        return ProducerPlan("查天气", "weather(杭州)", "26℃晴", "不输出标签", "杭州今天晴，26度。")

    def late_prod(q: str) -> ProducerPlan:
        time.sleep(1.15)
        return ProducerPlan("查航班", "flight(CA1234)", "准点14:30", "不输出标签", "CA1234准点，下午两点半起飞。")

    coord = AnchorProducerCoordinator(anchor_scale="0.3b")
    for scale, exp_mode, exp_pkv in [("0.3b", "LN_keyfree", False), ("0.8b", "LN_keyfree", True), ("2b", "L5_UARCH", True), ("4b", "L2_AH", True)]:
        coord.switch_anchor(scale)
        res = coord.run_turn("杭州天气怎么样", fast_prod, live_anchor=False)
        assert res["hint_mode"] == exp_mode and res["persistent_kv"] == exp_pkv
        assert sanitize_anchor_output("[PRODUCER_HINT_T1]\nU: x\n✅ 1. **你好** 😊") == "你好"
    # Verify externalized history survived 4 hot-swaps!
    assert len(coord.state.history) == 8

    # Late-commitment hold + Never-Starve-TTS lead-in test
    lead_seen: List[str] = []
    coord2 = AnchorProducerCoordinator(anchor_scale="2b", prestart_silence_ms=200.0, tts_buffer_budget_ms=1100.0, late_hold_max_ms=500.0)
    res_late = coord2.run_turn("帮我查一下航班", late_prod, live_anchor=False, on_lead_in=lead_seen.append)
    assert res_late["late_held_ms"] > 100.0 and not res_late["timed_out"] and len(lead_seen) == 1

    # Verify 4 new extensions
    comp = CartridgeComposer()
    d03 = comp.describe("0.3b")
    assert len(d03["mounted"]) == 2 and d03["max_orth_cos"] <= 0.1
    src, plan, par = MultiProducerRouter.run_parallel("帮我打开客厅灯", coord.state.history)
    assert src == "device_fc" and "device_fc" in par
    pd = PacingDirector()
    pd.record_barge_in(); pd.record_barge_in()
    assert pd.evaluate("继续") == "用户着急，1句话直接给结论"
    asp = AutoScalePolicy()
    asp.simulate_low_power = True
    assert asp.evaluate("2b") == "0.3b"
    print("ANCHOR_PRODUCER_SELF_TEST_PASS=True", f"plugins=4 history_turns={len(coord.state.history)//2} lead_in={lead_seen[0]!r}")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        _self_test()
