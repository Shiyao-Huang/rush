#!/usr/bin/env python3
"""Export the weights a model needs into the layout the Mac app bundles (no torch / .pt at runtime).

  python3 packaging/export_weights.py OUT_DIR [--models rush-0.3b[,rush-0.8b,...]]

OUT_DIR/
  MNN-Pocket-0.3B/  audio_pkg/  [Qwen3.5-0.8B/]       frozen bases + Qwen3-ASR encoder (APFS clones of local_weights)
  cache/adapters/*.safetensors + .json                  DualFFN adapters, stored fp16 (runtime casts to fp16 anyway)
  cache/routers/*.safetensors                           DualFFN-MoE router
  cache/encoders/*.safetensors + .json                  pruned encoders (Edge)
  cache/whisper_mel_filters_201x128.npy
  MANIFEST.json                                         every file: size + sha256; sources and licenses

The app sets RUSH_WEIGHTS_DIR=OUT_DIR and RUSH_CACHE_DIR=OUT_DIR/cache. Sources are only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from rushlive.adapters import convert_checkpoint  # noqa: E402
from rushlive.paths import AUDIO_PKG, CACHE_DIR, MODELS, model_spec  # noqa: E402

BASE_FILES_SKIP = {"FILES.txt"}
ENCODER_FILES = ["audio_tower.safetensors", "config.json", "preprocessor_config.json"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def clone(src: Path, dst: Path) -> None:
    """APFS copy-on-write clone (free until modified); falls back to a normal copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True).returncode != 0:
        shutil.copy2(src, dst)


def export_adapter(ckpt: Path, out_cache: Path) -> None:
    st, meta = convert_checkpoint(ckpt)  # dev machine: converts from .pt once (torch), else reuses the cache
    w = {k: (v.astype(mx.float16) if v.dtype == mx.float32 else v) for k, v in mx.load(str(st)).items()}
    dst = out_cache / "adapters" / st.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst), w)
    meta = dict(meta, stored_dtype="float16")
    dst.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--models", default="rush-0.3b")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    cache = out / "cache"
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    t0 = time.time()
    for m in models:
        spec = model_spec(m)
        base = Path(spec["base_dir"])
        dst_base = out / (base.name if base.name != "snapshots" else "Qwen3.5-0.8B")
        if spec["arch"] == "qwen3_5":
            dst_base = out / "Qwen3.5-0.8B"
        for f in base.iterdir():
            if f.is_file() and f.name not in BASE_FILES_SKIP:
                clone(f.resolve(), dst_base / f.name)
        if spec.get("frontend"):  # Edge: pruned encoder converted into cache/encoders
            from rushlive.encoder import _load_pruned

            _load_pruned(spec["frontend"])
            stem = Path(spec["frontend"]).stem
            for suf in (".safetensors", ".json"):
                clone(CACHE_DIR / "encoders" / f"{stem}{suf}", cache / "encoders" / f"{stem}{suf}")
        for ck in {str(v) for v in spec["adapters"].values()}:
            export_adapter(Path(ck), cache)
        if spec.get("router"):
            stem = Path(spec["router"]).stem
            src = CACHE_DIR / "routers" / f"{stem}.safetensors"
            if not src.exists():
                from rushlive.engine import _load_router

                _load_router(spec["router"])
            clone(src, cache / "routers" / f"{stem}.safetensors")
        print(f"[export] {m}: {time.time() - t0:.1f}s", flush=True)
    for f in ENCODER_FILES:  # shared full Qwen3-ASR encoder (all non-Edge models)
        clone(AUDIO_PKG / f, out / "audio_pkg" / f)
    clone(CACHE_DIR / "whisper_mel_filters_201x128.npy", cache / "whisper_mel_filters_201x128.npy")

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "models": models,
        "licenses": {"MNN-Pocket-0.3B": "Apache-2.0 (taobao-mnn/MNN-Pocket-0.3B, LICENSE.txt included)",
                     "audio_pkg": "Qwen3-ASR encoder — confirm upstream license before public distribution",
                     "adapters": "Rush DualFFN adapters (Team A, native-duplex-pretrain)"},
        "files": {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(v["bytes"] for v in manifest["files"].values())
    print(f"[export] {len(files)} files, {total / 2 ** 30:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
