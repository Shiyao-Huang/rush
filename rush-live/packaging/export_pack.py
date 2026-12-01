#!/usr/bin/env python3
"""Export the private part of downloadable model packs (Rush adapters, pruned encoders) for the GB10 download service.

  python3 packaging/export_pack.py OUT_DIR --models rush-0.8b,rush-0.3b-edge

OUT_DIR/<model>/files/cache/adapters/<stem>.safetensors + .json   (fp16; runtime casts to fp16 anyway)
OUT_DIR/<model>/files/cache/encoders/<stem>.safetensors + .json   (Edge's pruned encoder, fp16)
Public bases (Qwen3.5-0.8B) are downloaded on GB10 itself (packaging/gb10/fetch_qwen35.sh), not exported here.
Models whose base ships inside the app (MNN-Pocket-0.3B, Qwen3-ASR) only need their private files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packaging"))

import mlx.core as mx  # noqa: E402

from export_weights import export_adapter  # noqa: E402
from rushlive.encoder import _load_pruned  # noqa: E402
from rushlive.paths import CACHE_DIR, model_spec  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--models", default="rush-0.8b,rush-0.3b-edge")
    a = ap.parse_args()
    for m in [x.strip() for x in a.models.split(",") if x.strip()]:
        spec = model_spec(m)
        cache = Path(a.out) / m / "files" / "cache"
        for ck in sorted({str(v) for v in spec["adapters"].values()}):
            export_adapter(Path(ck), cache)
        if spec.get("frontend"):
            _load_pruned(spec["frontend"])  # converts once into CACHE_DIR/encoders
            stem = Path(spec["frontend"]).stem
            src = CACHE_DIR / "encoders" / f"{stem}.safetensors"
            w = {k: (v.astype(mx.float16) if v.dtype == mx.float32 else v) for k, v in mx.load(str(src)).items()}
            dst = cache / "encoders" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(str(dst), w)
            meta = json.loads(src.with_suffix(".json").read_text())
            meta["stored_dtype"] = "float16"
            dst.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        files = sorted(p for p in (Path(a.out) / m / "files").rglob("*") if p.is_file())
        print(f"[pack] {m}: {len(files)} files, {sum(p.stat().st_size for p in files) / 2 ** 20:.0f} MB")


if __name__ == "__main__":
    main()
