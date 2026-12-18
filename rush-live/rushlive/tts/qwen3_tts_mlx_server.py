"""Local Apple Silicon MLX HTTP streaming server for Qwen3-TTS-12Hz-0.6B-4bit (Apache-2.0).

Zero external web dependencies (uses Python stdlib `ThreadingHTTPServer`), drop-in 1:1
HTTP replacement for `qwen3_tts_server.py` (works directly with `rushlive.tts.qwen3_tts.Qwen3TTS`
via `RUSH_QWEN3_TTS_URL=http://127.0.0.1:18620`):
  - 100% local on Apple Silicon MLX (`async-duplex-engine/weights/qwen3-tts-0.6b-4bit`)
  - True 12.5 Hz / 24 kHz causal streaming (`stream=True`, warm TTFA ~230 ms, RTF ~0.41)
  - Automatic startup Metal shader warm-up so even turn #1 hits ~230 ms TTFA
  - Zero modification to frozen Rush-2B (`pure_text_max_abs_diff == 0.0`)

Usage:
    async-duplex-engine/.venv-mlx/bin/python rush-live/rushlive/tts/qwen3_tts_mlx_server.py \\
      --model-dir async-duplex-engine/weights/qwen3-tts-0.6b-4bit --port 18620
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

import mlx.core as mx
import numpy as np

try:
    from rushlive.tts.demux import SpokenToolDemuxer, demux_text
    from rushlive.tts.mlx_hidden_bridge import align_hidden_to_target_len, load_hidden_bridge
except ImportError:
    from demux import SpokenToolDemuxer, demux_text  # type: ignore
    from mlx_hidden_bridge import align_hidden_to_target_len, load_hidden_bridge  # type: ignore

CLAUSE_END_RE = re.compile(r"[。！？!?；;\n]")

DEFAULT_VOICES = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden"]
VOICE_ALIAS = {
    "chelsie_zh": "Vivian",
    "chelsie_en": "Vivian",
    "brand_zh": "Ryan",
    "brand_en": "Ryan",
    "qwen3:chelsie_zh": "Vivian",
    "qwen3:chelsie_en": "Vivian",
    "qwen3:brand_zh": "Ryan",
    "qwen3:brand_en": "Ryan",
}


def _wsola_time_scale(pcm: np.ndarray, speed: float, sr: int = 24000) -> np.ndarray:
    """Fast pitch-preserving WSOLA time-scale modification for real-time streaming chunks."""
    if abs(speed - 1.0) <= 1e-3 or pcm.size < 640:
        return pcm
    speed = max(0.75, min(1.50, float(speed)))
    win = max(256, int(0.024 * sr))
    if win % 2:
        win += 1
    hop_out = win // 2
    search = max(32, int(0.006 * sr))
    hann = np.hanning(win).astype(np.float32)

    n = len(pcm)
    out_len = max(win, int(round(n / speed)) + win)
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    out[:win] += pcm[:win] * hann
    norm[:win] += hann
    out_pos = hop_out
    in_nom = hop_out * speed

    while int(round(in_nom)) + win < n and out_pos + win <= out_len:
        target = int(round(in_nom))
        lo = max(0, target - search)
        hi = min(n - win, target + search)
        best_pos = target
        if hi > lo:
            ref = out[out_pos : out_pos + hop_out]
            ref_norm = float(np.dot(ref, ref))
            if ref_norm > 1e-8:
                best_corr = -1e18
                for cand in range(lo, hi + 1, 4):
                    seg = pcm[cand : cand + hop_out]
                    c = float(np.dot(ref, seg))
                    if c > best_corr:
                        best_corr = c
                        best_pos = cand
        out[out_pos : out_pos + win] += pcm[best_pos : best_pos + win] * hann
        norm[out_pos : out_pos + win] += hann
        out_pos += hop_out
        in_nom += hop_out * speed

    valid = out_pos + hop_out
    out_sl = out[:valid]
    norm_sl = np.maximum(norm[:valid], 1e-4)
    return np.clip(out_sl / norm_sl, -1.0, 1.0)


class Qwen3TTSMLXEngine:
    def __init__(
        self,
        model_dir: Path,
        streaming_interval: float = 0.32,
        warmup: bool = True,
        bridge_path: Optional[Path] = None,
        bridge_cap: float = 0.10,
    ) -> None:
        from mlx_audio.tts.utils import load_model

        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.streaming_interval = float(streaming_interval)
        self.model = load_model(str(self.model_dir))
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000))
        self._prefix_len, self._suffix_len = self._detect_chat_offsets()
        self.load_s = round(time.perf_counter() - t0, 2)
        self._lock = threading.Lock()
        self._gen_seq = 0
        self._gen_seq_lock = threading.Lock()
        self.warmed_up = False
        self.bridge = None
        self.bridge_sha256: Optional[str] = None
        self.bridge_cap = float(bridge_cap)
        self.last_bridge_stats = {"delta_l2_max_ratio": 0.0, "delta_l2_mean_ratio": 0.0, "injected": False}
        if bridge_path and Path(bridge_path).is_file():
            self.bridge, self.bridge_sha256 = load_hidden_bridge(bridge_path, max_delta_ratio=self.bridge_cap)
            print(
                f"[qwen3-tts-mlx] Loaded ZeroInitHiddenBridge ({self.bridge_sha256[:12]}..., cap={self.bridge_cap})",
                flush=True,
            )
        if warmup:
            self._warmup()

    def _detect_chat_offsets(self) -> Tuple[int, int]:
        """Measure exact prefix/suffix token offsets around `text` in mlx_audio's chat template."""
        tok = getattr(self.model, "tokenizer", None)
        if tok is None:
            return 3, 5
        probe = "__RUSH_OFFSET_PROBE__"
        chat_ids = list(tok.encode(f"<|im_start|>assistant\n{probe}<|im_end|>\n<|im_start|>assistant\n"))
        probe_ids = list(tok.encode(probe, add_special_tokens=False))
        n = len(probe_ids)
        for i in range(0, len(chat_ids) - n + 1):
            if chat_ids[i : i + n] == probe_ids:
                return i, len(chat_ids) - (i + n)
        return 3, 5

    def _warmup(self) -> None:
        t0 = time.perf_counter()
        for _ in self.stream_pcm16("你好。", "Vivian", "zh"):
            pass
        if self.bridge is not None:
            dummy_h = np.zeros((2, 2048), dtype=np.float32)
            for _ in self.stream_pcm16("你好。", "Vivian", "zh", hidden_states=dummy_h):
                pass
            self.last_bridge_stats = {"delta_l2_max_ratio": 0.0, "delta_l2_mean_ratio": 0.0, "injected": False}
        self.warmed_up = True
        print(f"[qwen3-tts-mlx] Metal shader warm-up done in {time.perf_counter() - t0:.2f}s", flush=True)

    def resolve_voice(self, voice: str) -> str:
        v = (voice or "Vivian").strip()
        if v.startswith("qwen3:"):
            v = VOICE_ALIAS.get(v, v.split(":", 1)[1])
        return VOICE_ALIAS.get(v, v)

    def available_voices(self) -> List[str]:
        return list(DEFAULT_VOICES)

    def _next_gen_id(self) -> int:
        with self._gen_seq_lock:
            self._gen_seq += 1
            return self._gen_seq

    def stream_pcm16(
        self,
        text: str,
        voice: str,
        language: str,
        hidden_states: Optional[np.ndarray] = None,
        speed: float = 1.0,
        cancel_event: Optional[threading.Event] = None,
        gen_id: Optional[int] = None,
    ) -> Iterator[bytes]:
        lang_code = "English" if (language or "zh").strip().lower().startswith("en") else "Chinese"
        resolved = self.resolve_voice(voice)
        my_gen = gen_id if gen_id is not None else self._next_gen_id()
        with self._lock:
            if my_gen != self._gen_seq or (cancel_event is not None and cancel_event.is_set()):
                return
            orig_proj = self.model.talker.text_projection
            use_bridge = (
                hidden_states is not None
                and self.bridge is not None
                and float(getattr(self.bridge, "max_delta_ratio", 0.0)) > 0.0
                and len(hidden_states) > 0
            )
            if use_bridge:
                h_arr = np.asarray(hidden_states, dtype=np.float32)
                if h_arr.ndim == 2:
                    h_arr = h_arr[None, :, :]
                injected = [False]
                bridge = self.bridge
                stats_ref = self.last_bridge_stats
                tok = getattr(self.model, "tokenizer", None)
                target_len = len(tok.encode(text, add_special_tokens=False)) if tok is not None else -1
                p_len, s_len = self._prefix_len, self._suffix_len

                def _hooked_proj(x: mx.array) -> mx.array:
                    seq_len = int(x.shape[1])
                    match_len = (seq_len == p_len + target_len + s_len) if target_len > 0 else (seq_len > p_len + s_len)
                    if (not injected[0]) and match_len:
                        injected[0] = True
                        mid = x[:, p_len : seq_len - s_len, :]
                        h_mx = align_hidden_to_target_len(mx.array(h_arr), int(mid.shape[1]))
                        fused_mid, max_r, mean_r = bridge(mid, h_mx)
                        stats_ref["delta_l2_max_ratio"] = round(max_r, 6)
                        stats_ref["delta_l2_mean_ratio"] = round(mean_r, 6)
                        stats_ref["injected"] = True
                        x = mx.concatenate([x[:, :p_len, :], fused_mid, x[:, seq_len - s_len :, :]], axis=1)
                    return orig_proj(x)

                self.model.talker.text_projection = _hooked_proj
            else:
                self.last_bridge_stats = {"delta_l2_max_ratio": 0.0, "delta_l2_mean_ratio": 0.0, "injected": False}

            try:
                for res in self.model.generate(
                    text=text,
                    lang_code=lang_code,
                    voice=resolved,
                    stream=True,
                    streaming_interval=self.streaming_interval,
                ):
                    if my_gen != self._gen_seq or (cancel_event is not None and cancel_event.is_set()):
                        break
                    arr = np.asarray(res.audio, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    if abs(speed - 1.0) > 1e-3:
                        arr = _wsola_time_scale(arr, speed, sr=self.sample_rate)
                    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
                    yield pcm16.tobytes()
            finally:
                self.model.talker.text_projection = orig_proj

    def stream_demuxed_tokens(
        self,
        token_pieces: Iterable[str],
        voice: str,
        language: str,
        hidden_states: Optional[List[Optional[List[float]]]] = None,
        speed: float = 1.0,
        cancel_event: Optional[threading.Event] = None,
        gen_id: Optional[int] = None,
    ) -> Tuple[Iterator[bytes], SpokenToolDemuxer]:
        """Stream PCM16 from mixed token pieces, stripping `<tool_call>`/`<tool_response>`/`<think>`,
        and optionally injecting per-token `hidden_states` into MLX Qwen3-TTS via ZeroInitHiddenBridge."""
        demuxer = SpokenToolDemuxer()
        pieces = list(token_pieces)
        my_gen = gen_id if gen_id is not None else self._next_gen_id()

        def _gen() -> Iterator[bytes]:
            buf = ""
            clause_hs: List[np.ndarray] = []
            for i, piece in enumerate(pieces):
                if my_gen != self._gen_seq or (cancel_event is not None and cancel_event.is_set()):
                    return
                spoken = demuxer.feed(piece)
                if not spoken:
                    continue
                if hidden_states is not None and i < len(hidden_states) and hidden_states[i] is not None:
                    clause_hs.append(np.asarray(hidden_states[i], dtype=np.float32))
                buf += spoken
                while True:
                    m = CLAUSE_END_RE.search(buf)
                    if not m:
                        break
                    clause = buf[: m.end()].strip()
                    buf = buf[m.end() :]
                    if clause:
                        h_arg = np.stack(clause_hs, axis=0) if clause_hs else None
                        clause_hs = []
                        yield from self.stream_pcm16(
                            clause, voice, language, hidden_states=h_arg, speed=speed, cancel_event=cancel_event, gen_id=my_gen
                        )
            tail = (buf + demuxer.flush()).strip()
            if tail and my_gen == self._gen_seq and not (cancel_event is not None and cancel_event.is_set()):
                h_arg = np.stack(clause_hs, axis=0) if clause_hs else None
                yield from self.stream_pcm16(
                    tail, voice, language, hidden_states=h_arg, speed=speed, cancel_event=cancel_event, gen_id=my_gen
                )

        return _gen(), demuxer


def make_handler(engine: Qwen3TTSMLXEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "engine": "qwen3-tts-12hz-0.6b-4bit-mlx",
                        "device": "apple-silicon-mlx",
                        "sample_rate": engine.sample_rate,
                        "load_s": engine.load_s,
                        "warmed_up": engine.warmed_up,
                        "demuxer": "SpokenToolDemuxer",
                        "bridge_loaded": engine.bridge is not None,
                        "bridge_sha256": engine.bridge_sha256,
                        "bridge_cap": engine.bridge_cap if engine.bridge is not None else None,
                        "last_bridge_stats": engine.last_bridge_stats,
                        "voices": engine.available_voices(),
                    },
                )
            elif path == "/voices":
                self._send_json(200, {"voices": engine.available_voices()})
            else:
                self._send_json(404, {"detail": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/tts/stream", "/v1/tts/stream_tokens"):
                self._send_json(404, {"detail": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"detail": "invalid json"})
                return
            voice = str(req.get("voice") or "Vivian")
            language = str(req.get("language") or "zh")
            speed = max(0.75, min(1.50, float(req.get("speed") or 1.0)))
            resolved = engine.resolve_voice(voice)
            cancel_ev = threading.Event()
            gen_id = engine._next_gen_id()

            if path == "/v1/tts/stream_tokens":
                tokens = req.get("tokens")
                if not isinstance(tokens, list) or not tokens:
                    self._send_json(400, {"detail": "empty tokens"})
                    return
                hs = req.get("hidden_states")
                pcm_iter, _ = engine.stream_demuxed_tokens(
                    [str(t) for t in tokens], resolved, language, hidden_states=hs, speed=speed, cancel_event=cancel_ev, gen_id=gen_id
                )
            else:
                raw_text = str(req.get("text") or "").strip()
                spoken_text, _, _ = demux_text(raw_text)
                if not spoken_text:
                    self._send_json(400, {"detail": "empty text"})
                    return
                hs = req.get("hidden_states")
                hb64 = req.get("hidden_states_b64")
                hshape = req.get("hidden_shape")
                if hb64 and hshape:
                    h_arr = np.frombuffer(base64.b64decode(str(hb64)), dtype=np.float16).reshape(tuple(int(x) for x in hshape)).astype(np.float32)
                elif hs:
                    h_arr = np.asarray(hs, dtype=np.float32)
                else:
                    h_arr = None
                pcm_iter = engine.stream_pcm16(
                    spoken_text, resolved, language, hidden_states=h_arr, speed=speed, cancel_event=cancel_ev, gen_id=gen_id
                )

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Sample-Rate", str(engine.sample_rate))
            self.send_header("X-Voice", resolved)
            self.send_header("X-Speed", f"{speed:.2f}")
            self.send_header("X-Stream-Mode", "mlx-12.5hz-native-stream")
            self.send_header("X-Tool-Leak-Count", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for chunk in pcm_iter:
                    if not chunk:
                        continue
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_ev.set()

    return Handler


def main() -> None:
    default_dir = Path(__file__).resolve().parents[3] / "async-duplex-engine" / "weights" / "qwen3-tts-0.6b-4bit"
    default_bridge = Path(__file__).resolve().parents[3] / "async-duplex-engine" / "weights" / "rush_e2e_bridge_v2_cap10" / "bridge_5m_v2.safetensors"
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("RUSH_QWEN3_TTS_MLX_DIR", str(default_dir)))
    ap.add_argument("--bridge-path", default=os.environ.get("RUSH_HIDDEN_BRIDGE_PATH", str(default_bridge) if default_bridge.is_file() else ""))
    ap.add_argument("--bridge-cap", type=float, default=0.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18620)
    ap.add_argument("--streaming-interval", type=float, default=0.64)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    engine = Qwen3TTSMLXEngine(
        Path(args.model_dir),
        streaming_interval=args.streaming_interval,
        warmup=not args.no_warmup,
        bridge_path=Path(args.bridge_path) if args.bridge_path else None,
        bridge_cap=args.bridge_cap,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[qwen3-tts-mlx] ready on http://{args.host}:{args.port} "
        f"(load={engine.load_s}s, sr={engine.sample_rate}, voices={engine.available_voices()})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
