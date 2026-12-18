"""Rush Live server: GPT-Live compatible realtime sessions for the Rush family (MLX, on-device).

  python3 -m rushlive.server --port 7870 [--quant w8|fp16|w4] [--models rush-0.3b,rush-0.8b | none]

Models are loaded/unloaded at runtime (POST /v1/models/{id}/load|unload, the demo's model menu switches);
a session.start for a model that is not loaded loads it first.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Set

import mlx.core as mx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .engine import GPU, RushEngine
from .paths import SAMPLES_DIR, USER_WEIGHTS, WEB_DIR, model_available, model_spec
from .protocol import (MODEL_IDS, ProtocolError, decode_pcm16, error_event, validate_session_start,
                       validate_session_update)
from .session import LiveSession
from .tts import TTSHub

STATE: Dict[str, object] = {"engines": {}, "tts": None, "quant": {}, "front": None, "default_quant": "w8"}
SESSIONS: Dict[str, "Hub"] = {}
LOADING: Set[str] = set()  # model ids being (re)loaded right now
ENGINE_LOCK = threading.Lock()  # one load/unload at a time (the GPU gate additionally fences live sessions)


class Hub:
    """Fan-out of one session's server events to the primary socket + sideband sockets."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.queue: "asyncio.Queue[dict]" = asyncio.Queue()
        self.sockets: Set[WebSocket] = set()
        self.session: Optional[LiveSession] = None

    def emit_threadsafe(self, ev: dict) -> None:
        self.loop.call_soon_threadsafe(self.queue.put_nowait, ev)

    async def pump(self) -> None:
        while True:
            ev = await self.queue.get()
            raw = json.dumps(ev, ensure_ascii=False)
            for ws in list(self.sockets):
                try:
                    await ws.send_text(raw)
                except Exception:
                    self.sockets.discard(ws)


def chip() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.machine()


def engines() -> Dict[str, RushEngine]:
    return STATE["engines"]  # type: ignore


def _load_locked(model: str, quant: str) -> RushEngine:
    LOADING.add(model)
    try:
        old = engines().pop(model, None)
        del old
        spec = model_spec(model)
        if spec.get("arch") == "async_v3_http":
            from .async_v3_engine import AsyncV3Engine

            eng = AsyncV3Engine(model=model, quant=quant)
            eng.warmup()
        else:
            with GPU.lock:  # a reload must not run Metal work alongside other models' live sessions
                mx.clear_cache()
                if STATE["front"] is None:
                    from .encoder import AudioFrontend

                    STATE["front"] = AudioFrontend(dtype=mx.float16)
                eng = RushEngine(model=model, quant=quant, front=STATE["front"])  # type: ignore[arg-type]
                eng.warmup()
        engines()[model] = eng  # type: ignore[assignment]
        STATE["quant"][model] = quant  # type: ignore[index]
        return eng  # type: ignore[return-value]
    finally:
        LOADING.discard(model)


def load_engine(model: str, quant: str) -> RushEngine:
    """(Re)load one model; every model shares the same frozen Qwen3-ASR encoder instance."""
    with ENGINE_LOCK:
        return _load_locked(model, quant)


def ensure_engine(model: str, quant: Optional[str] = None) -> RushEngine:
    """The loaded engine for `model`, loading it first if needed (no reload if it is already at `quant`)."""
    with ENGINE_LOCK:
        cur = engines().get(model)
        if cur is not None and (quant is None or cur.quant == quant):
            return cur
        return _load_locked(model, quant or str(STATE["default_quant"]))


def unload_engine(model: str) -> bool:
    """Drop a model and give its memory back. Live sessions on it must be closed first (they hold a reference)."""
    with ENGINE_LOCK:
        eng = engines().pop(model, None)
        STATE["quant"].pop(model, None)  # type: ignore[union-attr]
        if eng is None:
            return False
        del eng
        if STATE["front"] is not None and not any(e.front is STATE["front"] for e in engines().values()):
            STATE["front"] = None  # no loaded model uses the shared full encoder any more
        gc.collect()
        with GPU.lock:
            mx.clear_cache()
        return True


def live_sessions(model: Optional[str] = None) -> list:
    return [h for h in SESSIONS.values()
            if h.session and not h.session.closed.is_set() and (model is None or h.session.cfg["model"] == model)]


def _static_stack(model: str) -> dict:
    sp = model_spec(model)
    if sp.get("arch") == "async_v3_http":
        return {"model": model, "display": sp["display"], "note": sp.get("note"), "loaded": False,
                "base": {"name": sp["base_name"], "frozen": True, "arch": "Async Anchor-Producer (MLX + HTTP :8016)"},
                "encoder": {"name": "Qwen3-ASR 125Hz + Gate v5", "frozen": True},
                "router": None, "adapters": {}}
    return {"model": model, "display": sp["display"], "note": sp.get("note"), "loaded": False,
            "base": {"name": sp["base_name"], "frozen": True,
                     "arch": "Qwen3.5 (18 GatedDeltaNet + 6 gated attention)" if sp["arch"] == "qwen3_5" else "Qwen3ForCausalLM"},
            "encoder": {"name": "Qwen3-ASR encoder, 6-layer pruned" if sp.get("frontend") else "Qwen3-ASR encoder", "frozen": True},
            "router": {"source": sp["router"].name, "experts": {"en": "answer_en", "zh": "answer"}} if sp.get("router") else None,
            "adapters": {r: {"source": ck.name} for r, ck in sp["adapters"].items()}}


def dl_server() -> str:
    from .store import SERVER

    return SERVER


def downloads():
    if "downloads" not in STATE:
        from .store import Downloads

        STATE["downloads"] = Downloads()
    return STATE["downloads"]


def models_payload() -> dict:
    data = []
    dl = downloads()
    catalog = dl.catalog()
    for m in MODEL_IDS:
        e = engines().get(m)
        ent = {"id": m, "object": "model", "owned_by": "local", "family": "Rush", "display": model_spec(m)["display"],
               "state": "loading" if m in LOADING else ("loaded" if e is not None else ("unloaded" if model_available(m) else "not_downloaded")),
               "available": e is not None or model_available(m),
               "loaded": e is not None, "sessions": len(live_sessions(m)),
               "download": dl.info(m), "downloadable": m in catalog,
               "download_bytes": (catalog.get(m) or {}).get("total_bytes"),
               "installed": bool(USER_WEIGHTS and (USER_WEIGHTS / "installed" / f"{m}.json").exists())}
        if e is not None:
            ent.update(stack=e.meta, quant=e.quant, weights_mb=e.meta.get("weights_mb"), load_s=e.meta.get("load_s"))
        else:
            ent["stack"] = _static_stack(m)
        data.append(ent)
    hub_mlx_mb = round(mx.get_active_memory() / 2 ** 20, 1)
    hub_rss_mb = 0.0
    try:
        hub_rss_mb = round(int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()) / 1024.0, 1)
    except Exception:
        pass
    hub_mem_mb = round(max(hub_mlx_mb, hub_rss_mb), 1)
    e2b = engines().get("async-v3-2b-mlx")
    b2b_mb = round(float(e2b.meta.get("weights_mb") or 0.0), 1) if e2b else 0.0
    total_mem_mb = round(hub_mem_mb + b2b_mb, 1)
    return {
        "object": "list",
        "data": data,
        "runtime": {"engine": "MLX", "mlx": mx.__version__, "chip": chip(), "os": platform.platform(),
                    "server": f"rush-live {__version__}", "quant_options": ["fp16", "w8", "w4"],
                    "default_quant": STATE["default_quant"],
                    "hub_mem_mb": hub_mem_mb,
                    "backend_2b_mem_mb": b2b_mb,
                    "total_mem_mb": total_mem_mb,
                    "mem_mb": total_mem_mb,
                    "downloads": {"enabled": dl.enabled, "server": dl_server(), "reachable": dl.reachable},
                    "quant_notes": {"fp16": "参考精度", "w8": "与 fp32 参考几乎无损（tests/test_lm_parity.py）",
                                    "w4": "最小；回复会偏离参考（tests/test_lm_parity.py）"}},
    }


def create_app() -> FastAPI:
    app = FastAPI(title="Rush Live", version=__version__)

    @app.get("/health")
    async def health():
        return {"ok": True, "loading": bool(LOADING), "loading_models": sorted(LOADING), "models": sorted(engines()),
                "quant": STATE["quant"], "sessions": len(SESSIONS), "version": __version__}

    @app.get("/v1/models")
    async def models():
        return models_payload()

    @app.post("/v1/models/{model_id}/load")
    async def model_load(model_id: str, body: Optional[dict] = None):
        """Load a model (no-op if it is already loaded at that quantization). Returns /v1/models."""
        if model_id not in MODEL_IDS:
            return JSONResponse({"error": {"code": "model_not_found", "message": f"model must be one of {MODEL_IDS}"}}, 404)
        if model_id not in engines() and not model_available(model_id):
            return JSONResponse({"error": {"code": "model_not_downloaded",
                                           "message": f"{model_id} weights are not on this machine"}}, 409)
        quant = (body or {}).get("quant")
        if quant is not None and quant not in ("fp16", "w8", "w4"):
            return JSONResponse({"error": {"code": "invalid_value", "message": "quant must be fp16|w8|w4"}}, 400)
        try:
            await asyncio.get_running_loop().run_in_executor(None, ensure_engine, model_id, quant)
        except Exception as e:  # missing weights etc.
            return JSONResponse({"error": {"code": "model_load_failed", "message": repr(e)[:300]}}, 500)
        return models_payload()

    @app.post("/v1/models/{model_id}/download")
    async def model_download(model_id: str):
        """Download a model's weights from the model download service (GB10). 202 while it runs; progress is in
        /v1/models[].download {state, bytes_done, bytes_total, bytes_per_s, error}."""
        if model_id not in MODEL_IDS:
            return JSONResponse({"error": {"code": "model_not_found", "message": f"model must be one of {MODEL_IDS}"}}, 404)
        if model_id in engines() or model_available(model_id):
            return models_payload()
        dl = downloads()
        if not dl.enabled:
            return JSONResponse({"error": {"code": "download_unavailable",
                                           "message": "this server has no model download service configured"}}, 409)
        dl.start(model_id)
        return JSONResponse(models_payload(), 202)

    @app.post("/v1/models/{model_id}/download/cancel")
    async def model_download_cancel(model_id: str):
        downloads().cancel(model_id)
        return models_payload()

    @app.post("/v1/models/{model_id}/remove")
    async def model_remove(model_id: str):
        """Delete a downloaded model's files (bundled models cannot be removed). Unload it first."""
        if model_id in engines():
            return JSONResponse({"error": {"code": "model_loaded", "message": "unload the model first"}}, 409)
        freed = await asyncio.get_running_loop().run_in_executor(None, downloads().remove, model_id)
        out = models_payload()
        out["freed_bytes"] = freed
        return out

    @app.post("/v1/models/{model_id}/unload")
    async def model_unload(model_id: str, body: Optional[dict] = None):
        """Unload a model and free its memory. 409 model_in_use while live sessions use it, unless {"force": true}
        (those sessions are closed with reason "model_unloaded")."""
        if model_id not in MODEL_IDS:
            return JSONResponse({"error": {"code": "model_not_found", "message": f"model must be one of {MODEL_IDS}"}}, 404)
        if model_id in LOADING:
            return JSONResponse({"error": {"code": "model_loading", "message": f"{model_id} is loading"}}, 409)
        users = live_sessions(model_id)
        if users and not (body or {}).get("force"):
            return JSONResponse({"error": {"code": "model_in_use", "message": f"{len(users)} live session(s) use {model_id}",
                                           "sessions": [h.session.id for h in users]}}, 409)
        for h in users:
            closed = h.session.close("model_unloaded")
            for sock in list(h.sockets):
                try:
                    await sock.send_text(json.dumps(closed))
                    await sock.close(code=1001)
                except Exception:
                    pass
        await asyncio.get_running_loop().run_in_executor(None, unload_engine, model_id)
        return models_payload()

    @app.get("/v1/voices")
    async def voices():
        tts: TTSHub = STATE["tts"]  # type: ignore
        return {"object": "list", "data": tts.voices if tts else [],
                "default_engine": tts.default_engine if tts else None,
                "auto": {"zh": (tts.pick_voice("zh", "auto") or {}).get("id") if tts else None,
                         "en": (tts.pick_voice("en", "auto") or {}).get("id") if tts else None},
                "auto_local": {"zh": (tts.pick_voice("zh", "auto:local") or {}).get("id") if tts else None,
                               "en": (tts.pick_voice("en", "auto:local") or {}).get("id") if tts else None},
                "cloud": {"provider": "Volcengine Doubao TTS", "available": bool(tts and tts.volc.available),
                          "last_ttfb_ms": tts.volc.last_ttfb_ms if tts else None, "errors": tts.cloud_errors if tts else 0}}

    @app.post("/v1/engine")
    async def engine_reload(body: dict):
        quant = body.get("quant")
        if quant not in ("fp16", "w8", "w4"):
            return JSONResponse({"error": {"code": "invalid_value", "message": "quant must be fp16|w8|w4"}}, 400)
        targets = [body["model"]] if body.get("model") else list(engines())
        if any(t not in MODEL_IDS for t in targets):
            return JSONResponse({"error": {"code": "model_not_found", "message": f"model must be one of {MODEL_IDS}"}}, 400)
        if any(h.session and h.session.state in ("thinking", "speaking") for h in SESSIONS.values()):
            return JSONResponse({"error": {"code": "busy", "message": "a reply is in progress"}}, 409)
        loop = asyncio.get_running_loop()
        for t in targets:
            eng = await loop.run_in_executor(None, load_engine, t, quant)
            for h in SESSIONS.values():
                if h.session and h.session.cfg["model"] == t:
                    h.session.engine = eng
        return models_payload()

    @app.get("/v1/live/anchors")
    async def list_anchors():
        from .anchor_producer import AnchorRegistry
        return AnchorRegistry.describe_all()

    @app.get("/v1/live/observability")
    async def live_observability():
        rss_mb = 0.0
        try:
            rss_mb = round(int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()) / 1024.0, 1)
        except Exception:
            pass
        hub_mlx_mb = round(mx.get_active_memory() / 2 ** 20, 1)
        hub_mem_mb = round(max(hub_mlx_mb, rss_mb), 1)
        e2b = engines().get("async-v3-2b-mlx")
        b2b_mb = round(float(e2b.meta.get("weights_mb") or 0.0), 1) if e2b else 0.0
        total_mem_mb = round(hub_mem_mb + b2b_mb, 1)
        sessions_out = []
        for sid, hub in list(SESSIONS.items()):
            sess = hub.session
            if sess is None:
                continue
            m = sess.obs_metrics
            turns = int(m.get("turns", 0))
            hits = int(m.get("producer_hits", 0))
            p_cnt = int(m.get("producer_count", 0))
            ttfa_cnt = int(m.get("ttfa_count", 0))
            tts_cnt = int(m.get("tts_ttfb_count", 0))
            p = sess.anchor_coord.profile
            sessions_out.append({
                "session_id": sess.id,
                "state": sess.state,
                "anchor_scale": p.scale,
                "model_id": p.model_id,
                "anchor_mode": sess.anchor_coord.state.mode,
                "producer_backend": sess.anchor_coord.state.producer_backend,
                "hint_mode": p.hint_mode,
                "persistent_kv": p.persistent_kv,
                "turns": turns,
                "producer_hits": hits,
                "producer_hit_rate": round(hits / turns, 3) if turns else 0.0,
                "avg_ttfa_ms": round(m["ttfa_ms_sum"] / ttfa_cnt, 1) if ttfa_cnt else None,
                "avg_tts_ttfb_ms": round(m["tts_ttfb_ms_sum"] / tts_cnt, 1) if tts_cnt else None,
                "avg_producer_ms": round(m["producer_ms_sum"] / p_cnt, 2) if p_cnt else None,
                "hot_swaps": int(m.get("hot_swaps", 0)),
                "history_turns": len(sess.anchor_coord.state.history) // 2,
                "underruns": int(m.get("underruns", 0)),
                "cartridges": sess.cartridge_composer.describe(p.scale),
                "autoscale": {
                    "enabled": sess.autoscale.enabled,
                    "simulate_low_power": sess.autoscale.simulate_low_power,
                    "pressure": sess.autoscale.last_pressure,
                },
                "recent_events": list(m.get("recent_events", []))[-20:],
            })
        return {"rss_mb": rss_mb, "hub_mem_mb": hub_mem_mb, "backend_2b_mem_mb": b2b_mb, "total_mem_mb": total_mem_mb, "active_sessions": len(sessions_out), "sessions": sessions_out}

    @app.get("/v1/live/cartridges")
    async def list_cartridges(scale: str = "2b"):
        from .anchor_producer import CartridgeComposer
        return CartridgeComposer().describe(scale)

    @app.post("/v1/live/config")
    async def save_live_config(body: dict):
        from .tools import WebSearchTool
        key = str(body.get("zhipu_api_key") or body.get("ZHIPU_API_KEY") or "").strip()
        cfg_dir = Path.home() / "Library" / "Application Support" / "RushLive"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = cfg_dir / "config.json"
        data = {}
        if cfg_path.exists():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        if key:
            data["ZHIPU_API_KEY"] = key
            os.environ["ZHIPU_API_KEY"] = key
        cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(cfg_path, 0o600)
        STATE["tools"] = WebSearchTool()
        return {"ok": True, "web_search_available": bool(STATE["tools"].available)}

    @app.get("/samples/{name}.wav")
    async def sample(name: str):
        p = (SAMPLES_DIR / f"{name}.wav").resolve()
        if p.parent != SAMPLES_DIR.resolve() or not p.exists():
            return JSONResponse({"error": "not found"}, 404)
        return FileResponse(str(p), media_type="audio/wav")

    @app.websocket("/v1/live/sessions")
    async def live(ws: WebSocket):
        await ws.accept()
        hub = Hub(asyncio.get_running_loop())
        hub.sockets.add(ws)
        pump = asyncio.create_task(hub.pump())
        sess: Optional[LiveSession] = None
        try:
            try:
                first = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=15))
            except asyncio.TimeoutError:
                await ws.send_text(json.dumps(error_event(ProtocolError("session_start_timeout", "Send session.start first"))))
                return
            if first.get("type") != "session.start":
                await ws.send_text(json.dumps(error_event(ProtocolError("invalid_event", "First event must be session.start"),
                                                          first.get("event_id"))))
                return
            tts: TTSHub = STATE["tts"]  # type: ignore
            try:
                cfg = validate_session_start(first.get("session"), [v["id"] for v in tts.voices])
            except ProtocolError as e:
                await ws.send_text(json.dumps(error_event(e, first.get("event_id"))))
                return
            eng = engines().get(cfg["model"])
            if eng is None:  # not loaded yet: load it now (the demo shows "Loading <model>…"), then start
                try:
                    eng = await asyncio.get_running_loop().run_in_executor(None, ensure_engine, cfg["model"], None)
                except Exception as e:
                    await ws.send_text(json.dumps(error_event(ProtocolError(
                        "model_load_failed", f"{cfg['model']} could not be loaded: {e!r}"[:300], "session.model",
                        etype="server_error"), first.get("event_id"))))
                    return
            if hasattr(eng, "reset_history"):
                eng.reset_history()
            def _resolve_prod(mid: str):
                eng = engines().get(mid)
                if eng is None:
                    try:
                        eng = ensure_engine(mid, None)
                    except Exception:
                        return None
                return eng

            sess = LiveSession(
                eng,
                tts,
                cfg,
                hub.emit_threadsafe,
                tools=STATE.get("tools"),
                producer_engine=engines().get("async-v3-2b-mlx") or engines().get("rush-0.3b"),
                producer_resolver=_resolve_prod,
            )
            hub.session = sess
            SESSIONS[sess.id] = hub
            started = {"type": "session.started", "session": {
                "id": sess.id, "expires_at": int(time.time()) + 3600, "model": cfg["model"], "instructions": cfg.get("instructions"),
                "audio": {"format": {"type": "audio/pcm", "rate": cfg["rate"]}, "output": {"voice": cfg["voice"]}},
                "delegation": {"type": "client"},
                "rush": {**cfg["rush"], "stack": eng.meta, "mock": False,
                         "tools_available": {"web_search": bool(STATE.get("tools") and STATE["tools"].available)}},
            }}
            sess.trace("server", started)
            await ws.send_text(json.dumps(started, ensure_ascii=False))
            await _receive_loop(ws, hub, sess)
        except WebSocketDisconnect:
            pass
        finally:
            if sess is not None:
                closed = sess.close("connection_lost" if not sess.closed.is_set() else "close_requested")
                SESSIONS.pop(sess.id, None)
                try:
                    await ws.send_text(json.dumps(closed))
                except Exception:
                    pass
            await asyncio.sleep(0.05)
            pump.cancel()

    @app.websocket("/v1/live/sessions/{session_id}/attach")
    async def attach(ws: WebSocket, session_id: str):
        await ws.accept()
        hub = SESSIONS.get(session_id)
        if hub is None or hub.session is None:
            await ws.send_text(json.dumps(error_event(ProtocolError("session_not_found", f"No live session {session_id}"))))
            await ws.close()
            return
        hub.sockets.add(ws)
        try:
            await _receive_loop(ws, hub, hub.session, sideband=True)
        except WebSocketDisconnect:
            pass
        finally:
            hub.sockets.discard(ws)

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


async def _receive_loop(ws: WebSocket, hub: Hub, sess: LiveSession, sideband: bool = False) -> None:
    tts: TTSHub = STATE["tts"]  # type: ignore
    while not sess.closed.is_set():
        raw = await ws.receive_text()
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            hub.emit_threadsafe(error_event(ProtocolError("invalid_json", "Event is not valid JSON")))
            continue
        et, eid = ev.get("type"), ev.get("event_id")
        try:
            if et == "session.input_audio.append":
                if sideband:
                    raise ProtocolError("unsupported_command", "Audio can only be appended on the primary socket")
                sess.push_audio(decode_pcm16(ev.get("audio")))
                continue
            if et != "session.input_audio.append":
                sess.trace("client", {k: v for k, v in ev.items() if k != "audio"})
            if et == "session.input_audio.mute":
                sess.set_muted(True)
                hub.emit_threadsafe({"type": "session.input_audio.muted"})
            elif et == "session.input_audio.unmute":
                sess.set_muted(False)
                hub.emit_threadsafe({"type": "session.input_audio.unmuted"})
            elif et == "session.commentary.append":
                content = ev.get("content")
                if not isinstance(content, str) or not content.strip() or len(content) > 500:
                    raise ProtocolError("invalid_value", "content must be a non-empty string of at most 500 characters", "content")
                hub.emit_threadsafe({"type": "session.commentary.appended", "content": content})
                sess.commentary(content)
            elif et in ("session.instructions.append", "session.thinking.append"):
                raise ProtocolError("unsupported_command",
                                    "Rush models use their trained prompt; instruction/thinking context cannot be injected.")
            elif et == "session.update":
                rush, voice, instructions = validate_session_update(ev.get("session"), sess.cfg["rush"], [v["id"] for v in tts.voices])
                sess.cfg["rush"] = rush
                if voice is not None:
                    sess.cfg["voice"] = voice
                if instructions is not ...:
                    sess.cfg["instructions"] = instructions
                hub.emit_threadsafe({"type": "session.updated", "session": {
                    "id": sess.id, "model": sess.cfg["model"], "instructions": sess.cfg.get("instructions"),
                    "audio": {"output": {"voice": sess.cfg["voice"]}},
                    "rush": {**rush, "stack": sess.engine.meta}}})
            elif et == "rush.text.append":
                text = ev.get("text")
                if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                    raise ProtocolError("invalid_value", "text must be a non-empty string of at most 2000 characters", "text")
                sess.text_turn(text.strip())
            elif et == "rush.anchor.update":
                scale = ev.get("scale")
                mode = ev.get("mode")
                p_back = ev.get("producer_backend")
                def _resolve(mid: str):
                    eng = engines().get(mid)
                    if eng is None:
                        try:
                            eng = ensure_engine(mid, None)
                        except Exception:
                            return None
                    return eng
                await asyncio.get_running_loop().run_in_executor(
                    None, lambda: sess.hot_swap_anchor(scale=scale, mode=mode, producer_backend=p_back, engine_resolver=_resolve)
                )
            elif et == "rush.cartridge.update":
                sess.update_cartridges(list(ev.get("cartridges") or []), scale=ev.get("scale"))
            elif et == "rush.autoscale.update":
                def _resolve_as(mid: str):
                    eng = engines().get(mid)
                    if eng is None:
                        try:
                            eng = ensure_engine(mid, None)
                        except Exception:
                            return None
                    return eng
                await asyncio.get_running_loop().run_in_executor(
                    None, lambda: sess.set_autoscale(
                        enabled=ev.get("enabled"),
                        simulate_low_power=ev.get("simulate_low_power"),
                        engine_resolver=_resolve_as,
                    )
                )
            elif et == "rush.response.cancel":
                sess.cancel_response()
            elif et == "session.close":
                closed = sess.close("close_requested")
                hub.emit_threadsafe(closed)
                await asyncio.sleep(0.1)
                try:
                    await ws.close()
                except RuntimeError:
                    pass
                return
            elif et == "session.start":
                raise ProtocolError("session_already_started", "session.start can only be sent once")
            else:
                raise ProtocolError("unknown_event", f"Unknown event type '{et}'")
        except ProtocolError as e:
            hub.emit_threadsafe(error_event(e, eid))


def _watch_parent() -> None:
    """Mac app: RUSH_PARENT_PID = the app. If the app dies (crash, force quit), exit too — no orphaned server."""
    ppid = os.environ.get("RUSH_PARENT_PID")
    if not ppid:
        return

    def loop() -> None:
        while True:
            time.sleep(2)
            if os.getppid() != int(ppid):
                os._exit(0)

    threading.Thread(target=loop, daemon=True).start()


def _load_env_local() -> None:
    """Secrets live only in .env.local / config.json (0600, gitignored) or env. Never logged; only key names are reported."""
    from .paths import ROOT

    app_sup = Path.home() / "Library" / "Application Support" / "RushLive"
    names = []
    for p in (ROOT / ".env.local", app_sup / ".env.local"):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v
                names.append(k)
    cfg_json = app_sup / "config.json"
    if cfg_json.exists():
        try:
            obj = json.loads(cfg_json.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs and ks not in os.environ:
                        os.environ[ks] = vs
                        names.append(ks)
        except Exception:
            pass
    if names:
        print(f"[rush-live] .env.local: {', '.join(sorted(set(names)))}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Rush Live — GPT-Live style full-duplex server for the Rush family (MLX)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7870)
    ap.add_argument("--quant", default="w8", choices=["fp16", "w8", "w4"])
    ap.add_argument("--wired-gb", type=float, default=8.0,
                    help="keep up to this much MLX memory resident (0 = off). Without it, idle model weights get "
                         "swapped out under memory pressure and the first ticks take seconds (seen 2026-11-30)")
    ap.add_argument("--models", default="rush-0.3b",
                    help=f"preload, comma-separated ({','.join(MODEL_IDS)}), 'all' or 'none'; others load on demand")
    args = ap.parse_args()
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>`: every thread's stack -> log
    _load_env_local()
    _watch_parent()
    STATE["default_quant"] = args.quant
    if args.wired_gb > 0:  # before loading weights, so they are wired from the start (macOS 15+)
        try:
            cap = mx.metal.device_info()["max_recommended_working_set_size"] * 0.9
            lim = int(min(args.wired_gb * 2 ** 30, cap))
            mx.set_wired_limit(lim)
            print(f"[rush-live] MLX wired limit {lim / 2 ** 30:.1f} GB: model weights stay resident (no swap stalls)", flush=True)
        except Exception as e:
            print(f"[rush-live] wired limit not set ({e!r}); weights may be paged out under memory pressure", flush=True)
    t0 = time.time()
    from .tools import WebSearchTool

    STATE["tools"] = WebSearchTool()
    if STATE["tools"].available:  # warm the MCP session in the background (~0.8 s)
        threading.Thread(target=lambda: STATE["tools"]._tool_name(), daemon=True).start()
    print(f"[rush-live] web search tool (Zhipu MCP + GLM): {'on' if STATE['tools'].available else 'off (no GLM key)'}", flush=True)
    STATE["tts"] = TTSHub()
    STATE["tts"].warmup()  # type: ignore
    print(f"[rush-live] tts default engine: {STATE['tts'].default_engine}", flush=True)  # type: ignore
    pre = MODEL_IDS if args.models == "all" else [] if args.models == "none" else [x.strip() for x in args.models.split(",") if x.strip()]
    if args.models != "none" and "async-v3-2b-mlx" not in pre and model_available("async-v3-2b-mlx"):
        pre = ["async-v3-2b-mlx"] + pre
    if args.models != "none" and "rush-0.3b" not in pre and model_available("rush-0.3b"):
        pre.append("rush-0.3b")  # always preload rush-0.3b as real local background Producer
    for m in pre:
        load_engine(m, args.quant)
        print(f"[rush-live] {m} ready ({args.quant}) at {time.time() - t0:.1f}s", flush=True)
    print(f"[rush-live] serving {sorted(engines())} -> http://{args.host}:{args.port}", flush=True)
    import uvicorn

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning", ws_max_size=16 * 2 ** 20)


if __name__ == "__main__":
    main()
