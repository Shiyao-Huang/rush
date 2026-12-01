#!/usr/bin/env python3
"""Write <root>/<model>/manifest.json for every <root>/<model>/files/ tree, and <root>/index.json (stdlib only).

  python3 build_manifest.py ~/rush-models/public/v1 2026.11.30
"""
import hashlib
import json
import sys
import time
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


root, version = Path(sys.argv[1]).expanduser(), sys.argv[2]
now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
index = {"schema": 1, "updated": now, "models": {}}
for mdir in sorted(p for p in root.iterdir() if (p / "files").is_dir()):
    files = [{"path": f.relative_to(mdir / "files").as_posix(), "bytes": f.stat().st_size, "sha256": sha256(f)}
             for f in sorted((mdir / "files").rglob("*")) if f.is_file() and not f.name.endswith(".part")]
    man = {"schema": 1, "model": mdir.name, "version": version, "created": now,
           "total_bytes": sum(f["bytes"] for f in files), "files": files}
    (mdir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    index["models"][mdir.name] = {"version": version, "total_bytes": man["total_bytes"], "files": len(files)}
    print(f"{mdir.name}: {len(files)} files, {man['total_bytes'] / 2 ** 20:.0f} MB")
(root / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
