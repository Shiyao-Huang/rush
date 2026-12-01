"""Standalone FastAPI HTTP streaming server for Sophon-Realtime's Apache-2.0 Qwen3-TTS 1.7B Talker.

Loads `talker/` (`Qwen3-TTS-12Hz-1.7B`) and `voices/*.pt` (precomputed x-vector speaker embeddings,
e.g. `chelsie_zh.pt`, `chelsie_en.pt`, `brand_zh.pt`, `brand_en.pt`) plus optional zero-shot `.wav`/`.flac`
reference clips placed in `voices/`.

Usage:
    python3 -m rushlive.tts.qwen3_tts_server --model-dir /path/to/sophon_qwen3_tts --port 18620
"""
from __future__ import annotations

import argparse
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# Compatibility shim: qwen-tts 0.1.x calls @check_model_inputs() (transformers 4.x style),
# whereas transformers 5.x expects @check_model_inputs without parentheses.
try:
    import transformers as _tf
    import transformers.utils.generic as _tg

    if int(_tf.__version__.split(".", 1)[0]) >= 5:
        _orig_cmi = getattr(_tg, "check_model_inputs", None)
        if _orig_cmi is not None:
            def _compat_cmi(func=None, *args, **kwargs):
                return _orig_cmi if func is None else _orig_cmi(func, *args, **kwargs)

            _tg.check_model_inputs = _compat_cmi
except Exception:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem

LANG_MAP = {
    "zh": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "auto": "Auto",
}
_VOICE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


class TTSRequest(BaseModel):
    text: str
    voice: str = "chelsie_zh"
    language: str = "zh"
    sample_rate: int = 24000
    chunk_ms: int = 160
    stream_clauses: bool = True


def split_clauses(text: str, first_min_chars: int = 6) -> List[str]:
    """Split text into speakable clauses with an early first cut for low TTFA."""
    s = text.strip()
    if not s:
        return []
    out: List[str] = []
    first = True
    while s:
        m = re.search(r"[。！？!?；;\n]|[.](?=\s|$)", s)
        if first and (not m or m.start() > first_min_chars * 2) and len(s) >= first_min_chars:
            mc = re.search(r"[，,、：:]", s[first_min_chars - 1 :])
            if mc:
                cut = first_min_chars - 1 + mc.end()
                seg, s, first = s[:cut].strip(), s[cut:].strip(), False
                if seg:
                    out.append(seg)
                continue
        if not m:
            if s:
                out.append(s)
            break
        cut = m.end()
        seg, s, first = s[:cut].strip(), s[cut:].strip(), False
        if seg:
            out.append(seg)
    return out


class Qwen3TTSEngine:
    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        attn_impl: str = "sdpa",
        use_compile: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.talker_dir = self.model_dir / "talker"
        if not self.talker_dir.is_dir():
            self.talker_dir = self.model_dir
        self.voices_dir = self.model_dir / "voices"
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.attn_impl = attn_impl
        self.compiled = False
        self._lock = threading.Lock()
        self._voice_cache: Dict[str, List[VoiceClonePromptItem]] = {}

        t0 = time.perf_counter()
        load_kw = {"device_map": self.device, "dtype": self.dtype}
        if attn_impl and attn_impl != "auto":
            load_kw["attn_implementation"] = attn_impl
        self.model = Qwen3TTSModel.from_pretrained(str(self.talker_dir), **load_kw)
        if use_compile:
            try:
                cp = getattr(getattr(self.model.model, "talker", None), "code_predictor", None)
                if cp is not None:
                    self.model.model.talker.code_predictor = torch.compile(cp, mode="reduce-overhead")
                    self.compiled = True
            except Exception as exc:
                print(f"[qwen3-tts] torch.compile skipped: {exc}", flush=True)
        self.load_s = round(time.perf_counter() - t0, 2)
        self._preload_voices()

    def _preload_voices(self) -> None:
        if not self.voices_dir.is_dir():
            return
        for p in sorted(self.voices_dir.iterdir()):
            if p.suffix.lower() in (".pt", ".npy"):
                try:
                    self._load_voice_file(p)
                except Exception as exc:
                    print(f"[qwen3-tts] skip voice {p.name}: {exc}", flush=True)

    def _load_voice_file(self, path: Path) -> List[VoiceClonePromptItem]:
        name = path.stem.lower()
        ext = path.suffix.lower()
        if ext == ".pt":
            raw = torch.load(str(path), map_location="cpu", weights_only=True)
            emb = raw.detach().reshape(-1).to(device=self.model.device, dtype=self.dtype)
            items = [
                VoiceClonePromptItem(
                    ref_code=None,
                    ref_spk_embedding=emb,
                    x_vector_only_mode=True,
                    icl_mode=False,
                    ref_text=None,
                )
            ]
        elif ext == ".npy":
            arr = np.load(str(path))
            emb = torch.from_numpy(arr).reshape(-1).to(device=self.model.device, dtype=self.dtype)
            items = [
                VoiceClonePromptItem(
                    ref_code=None,
                    ref_spk_embedding=emb,
                    x_vector_only_mode=True,
                    icl_mode=False,
                    ref_text=None,
                )
            ]
        elif ext in (".wav", ".flac"):
            items = self.model.create_voice_clone_prompt(ref_audio=str(path), x_vector_only_mode=True)
        else:
            raise ValueError(f"unsupported voice file extension: {ext}")
        self._voice_cache[name] = items
        return items

    def available_voices(self) -> List[str]:
        found = set(self._voice_cache.keys())
        if self.voices_dir.is_dir():
            for p in self.voices_dir.iterdir():
                if p.suffix.lower() in (".pt", ".npy", ".wav", ".flac"):
                    found.add(p.stem.lower())
        return sorted(found)

    def resolve_voice(self, voice: str, lang_code: str) -> tuple[str, List[VoiceClonePromptItem]]:
        v = (voice or "chelsie").strip().lower()
        if v.startswith("qwen3:"):
            v = v.split("qwen3:", 1)[1]
        if not _VOICE_RE.match(v):
            v = f"chelsie_{lang_code}"
        candidates = [v, f"{v}_{lang_code}", f"chelsie_{lang_code}", "chelsie_zh"]
        for cand in candidates:
            if cand in self._voice_cache:
                return cand, self._voice_cache[cand]
            if self.voices_dir.is_dir():
                for ext in (".pt", ".npy", ".wav", ".flac"):
                    p = self.voices_dir / f"{cand}{ext}"
                    if p.is_file():
                        return cand, self._load_voice_file(p)
        raise FileNotFoundError(f"voice {voice!r} not found in {self.voices_dir}")

    def synthesize(self, text: str, voice: str, language: str) -> tuple[np.ndarray, int, str, float]:
        lang_key = (language or "zh").strip().lower()
        lang_code = "en" if lang_key.startswith("en") else "zh"
        lang_name = LANG_MAP.get(lang_key, LANG_MAP.get(lang_code, "Auto"))
        resolved, prompt_items = self.resolve_voice(voice, lang_code)
        t0 = time.perf_counter()
        with self._lock, torch.inference_mode():
            wavs, sr = self.model.generate_voice_clone(
                text=text,
                language=lang_name,
                voice_clone_prompt=prompt_items,
            )
        elapsed_s = time.perf_counter() - t0
        wav = np.asarray(wavs[0], dtype=np.float32)
        pcm = np.clip(wav * 32767.0, -32768, 32767).astype("<i2")
        return pcm, int(sr), resolved, elapsed_s


def create_app(engine: Qwen3TTSEngine) -> FastAPI:
    app = FastAPI(title="Rush Qwen3-TTS 1.7B Server")

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "engine": "qwen3-tts-1.7b",
            "device": engine.device,
            "dtype": str(engine.dtype),
            "attn_impl": engine.attn_impl,
            "compiled": engine.compiled,
            "load_s": engine.load_s,
            "voices": engine.available_voices(),
        }

    @app.get("/voices")
    def voices():
        return {"voices": engine.available_voices()}

    @app.post("/v1/tts/stream")
    def tts_stream(req: TTSRequest):
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty text")
        lang_code = "en" if (req.language or "zh").strip().lower().startswith("en") else "zh"
        try:
            resolved, _ = engine.resolve_voice(req.voice, lang_code)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        clauses = split_clauses(text) if req.stream_clauses else [text]
        sr_out = 24000
        chunk_samples = max(256, int(sr_out * max(20, req.chunk_ms) / 1000))

        def _gen():
            for seg in clauses:
                pcm, sr, _, _ = engine.synthesize(seg, resolved, req.language)
                step = max(256, int(sr * max(20, req.chunk_ms) / 1000))
                for i in range(0, len(pcm), step):
                    yield pcm[i : i + step].tobytes()

        headers = {
            "X-Sample-Rate": str(sr_out),
            "X-Voice": resolved,
            "X-Stream-Mode": "clause-chunked" if (req.stream_clauses and len(clauses) > 1) else "single",
            "X-Clauses": str(len(clauses)),
        }
        return StreamingResponse(_gen(), media_type="application/octet-stream", headers=headers)

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("RUSH_QWEN3_TTS_DIR", "/dev/shm/sophon_qwen3_tts"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18620)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn-impl", default="sdpa")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    engine = Qwen3TTSEngine(
        Path(args.model_dir),
        device=args.device,
        dtype=args.dtype,
        attn_impl=args.attn_impl,
        use_compile=args.compile,
    )
    print(
        f"[qwen3-tts] loaded in {engine.load_s}s attn={engine.attn_impl} compiled={engine.compiled} voices={engine.available_voices()}",
        flush=True,
    )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
