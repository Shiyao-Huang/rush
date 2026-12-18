"""GPT-Live compatible event schema: strict session config validation + event/error builders."""
from __future__ import annotations

import base64
import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MODEL_IDS = ["async-v3-2b-mlx", "rush-0.3b", "rush-0.3b-edge", "rush-0.8b"]
DEFAULT_RUSH = {
    "telemetry": False,
    "endpointing": {"eou_threshold": 0.88, "max_silence_ms": 1280},
    "barge_in": {"min_ms": 800},  # 800 ms sustained speech required to cut Rush off (prevents noise/short-pause false cuts)
    "vad": {"threshold_db": 14.0},  # speech frames must be this far above the room's noise floor (and voiced)
    "tools": {"web_search": True},
    "output": {"audio": True, "speed": 1.0},  # false = text-only replies: no voice, text appears as it decodes  # zh questions about weather/news/... are answered via Zhipu web search + GLM
}


class ProtocolError(Exception):
    def __init__(self, code: str, message: str, param: Optional[str] = None, etype: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.code, self.message, self.param, self.etype = code, message, param, etype


def error_event(err: ProtocolError, client_event_id: Optional[str] = None) -> dict:
    e: Dict[str, Any] = {"type": err.etype, "code": err.code, "message": err.message}
    if err.param:
        e["param"] = err.param
    if client_event_id:
        e["client_event_id"] = client_event_id
    return {"type": "error", "error": e}


def _only(obj: Any, allowed: List[str], path: str) -> dict:
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise ProtocolError("invalid_type", f"{path} must be an object", path)
    for k in obj:
        if k not in allowed:
            raise ProtocolError("unknown_parameter", f"Unknown parameter: '{path}.{k}'.", f"{path}.{k}")
    return obj


def _num(v: Any, lo: float, hi: float, path: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= float(v) <= hi):
        raise ProtocolError("invalid_value", f"{path} must be a number in [{lo}, {hi}]", path)
    return float(v)


def validate_rush(r: Any, base: dict, path: str = "session.rush") -> dict:
    out = copy.deepcopy(base)
    r = _only(r, ["telemetry", "endpointing", "barge_in", "vad", "tools", "output"], path)
    if "telemetry" in r:
        if not isinstance(r["telemetry"], bool):
            raise ProtocolError("invalid_type", f"{path}.telemetry must be a boolean", f"{path}.telemetry")
        out["telemetry"] = r["telemetry"]
    ep = _only(r.get("endpointing"), ["eou_threshold", "max_silence_ms"], f"{path}.endpointing")
    if "eou_threshold" in ep:
        out["endpointing"]["eou_threshold"] = _num(ep["eou_threshold"], 0.5, 0.99, f"{path}.endpointing.eou_threshold")
    if "max_silence_ms" in ep:
        out["endpointing"]["max_silence_ms"] = int(_num(ep["max_silence_ms"], 320, 3000, f"{path}.endpointing.max_silence_ms"))
    bi = _only(r.get("barge_in"), ["min_ms"], f"{path}.barge_in")
    if "min_ms" in bi:
        out["barge_in"]["min_ms"] = int(_num(bi["min_ms"], 160, 1600, f"{path}.barge_in.min_ms"))
    vd = _only(r.get("vad"), ["threshold_db"], f"{path}.vad")
    if "threshold_db" in vd:
        out["vad"]["threshold_db"] = float(_num(vd["threshold_db"], 6, 30, f"{path}.vad.threshold_db"))
    tl = _only(r.get("tools"), ["web_search"], f"{path}.tools")
    if "web_search" in tl:
        if not isinstance(tl["web_search"], bool):
            raise ProtocolError("invalid_type", f"{path}.tools.web_search must be a boolean", f"{path}.tools.web_search")
        out["tools"]["web_search"] = tl["web_search"]
    out.setdefault("output", {"audio": True, "speed": 1.0})
    oc = _only(r.get("output"), ["audio", "speed"], f"{path}.output")
    if "audio" in oc:
        if not isinstance(oc["audio"], bool):
            raise ProtocolError("invalid_type", f"{path}.output.audio must be a boolean", f"{path}.output.audio")
        out["output"]["audio"] = oc["audio"]
    if "speed" in oc:
        out["output"]["speed"] = float(_num(oc["speed"], 0.75, 1.50, f"{path}.output.speed"))
    return out


def validate_session_start(session: Any, voice_ids: List[str]) -> dict:
    s = _only(session, ["model", "instructions", "audio", "delegation", "rush"], "session")
    if not s:
        raise ProtocolError("missing_required_parameter", "session is required", "session")
    model = s.get("model")
    if model is None:
        raise ProtocolError("missing_required_parameter", "session.model is required", "session.model")
    if model not in MODEL_IDS:
        raise ProtocolError("model_not_found", f"Unknown model '{model}'. Available: {MODEL_IDS}", "session.model")
    raw_inst = s.get("instructions")
    if raw_inst is not None and not isinstance(raw_inst, str):
        raise ProtocolError("invalid_type", "session.instructions must be a string", "session.instructions")
    instructions = (raw_inst or "").strip()[:2000] or None
    audio = _only(s.get("audio"), ["format", "output", "input"], "session.audio")
    fmt = _only(audio.get("format"), ["type", "rate"], "session.audio.format")
    if fmt.get("type", "audio/pcm") != "audio/pcm":
        raise ProtocolError("invalid_value", "session.audio.format.type must be 'audio/pcm'", "session.audio.format.type")
    rate = fmt.get("rate", 24000)
    if rate not in (16000, 24000):
        raise ProtocolError("invalid_value", "session.audio.format.rate must be 24000 or 16000", "session.audio.format.rate")
    _only(audio.get("input"), [], "session.audio.input")
    out_cfg = _only(audio.get("output"), ["voice"], "session.audio.output")
    voice = out_cfg.get("voice", "auto")
    if voice not in ("auto", "auto:local") and voice not in voice_ids:
        raise ProtocolError("invalid_value", f"Unknown voice '{voice}' (see GET /v1/voices or use 'auto')",
                            "session.audio.output.voice")
    deleg = s.get("delegation")
    if deleg is not None:
        deleg = _only(deleg, ["type", "responses"], "session.delegation")
        if deleg.get("type") != "client":
            raise ProtocolError("unsupported_parameter", "Only client delegation is supported by Rush Live.",
                                "session.delegation.type")
    rush = validate_rush(s.get("rush"), DEFAULT_RUSH)
    return {"model": model, "instructions": instructions, "rate": int(rate), "voice": voice, "rush": rush}


def validate_session_update(session: Any, current: dict, voice_ids: List[str]) -> Tuple[dict, Optional[str], Any]:
    s = _only(session, ["rush", "audio", "instructions"], "session")
    voice = None
    if "audio" in s:
        a = _only(s["audio"], ["output"], "session.audio")
        o = _only(a.get("output"), ["voice"], "session.audio.output")
        if "voice" in o:
            voice = o["voice"]
            if voice not in ("auto", "auto:local") and voice not in voice_ids:
                raise ProtocolError("invalid_value", f"Unknown voice '{voice}'", "session.audio.output.voice")
    instructions: Any = ...
    if "instructions" in s:
        raw_inst = s["instructions"]
        if raw_inst is not None and not isinstance(raw_inst, str):
            raise ProtocolError("invalid_type", "session.instructions must be a string", "session.instructions")
        instructions = (raw_inst or "").strip()[:2000] or None
    rush = validate_rush(s.get("rush"), current) if "rush" in s else current
    return rush, voice, instructions


def decode_pcm16(b64: Any) -> np.ndarray:
    if not isinstance(b64, str) or not b64:
        raise ProtocolError("invalid_audio", "audio must be a non-empty base64 string", "audio")
    try:
        raw = base64.b64decode(b64, validate=False)
    except Exception:
        raise ProtocolError("invalid_audio", "audio is not valid base64", "audio")
    if len(raw) == 0 or len(raw) % 2:
        raise ProtocolError("invalid_audio", "PCM16 audio must contain an even, non-zero number of bytes", "audio")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def encode_pcm16(x: np.ndarray) -> str:
    if x.dtype != np.int16:
        x = np.clip(np.asarray(x, dtype=np.float32) * 32768.0, -32768, 32767).astype("<i2")
    return base64.b64encode(x.astype("<i2").tobytes()).decode("ascii")
