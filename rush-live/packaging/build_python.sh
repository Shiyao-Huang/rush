#!/usr/bin/env bash
# Relocatable CPython 3.12 (python-build-standalone via uv) + Rush Live's runtime deps, for the Mac app bundle.
# Versions pinned to the dev environment the parity tests ran on. No torch / transformers (weights are pre-converted).
#   bash packaging/build_python.sh build/python
set -euo pipefail
OUT="${1:?usage: build_python.sh OUT_DIR}"
PY_VER="3.12"

uv python install "$PY_VER" >/dev/null
SRC="$(dirname "$(dirname "$(uv python find --managed-python "$PY_VER")")")"   # .../cpython-3.12.x-macos-aarch64-none
SRC="$(cd "$SRC" && pwd -P)"   # resolve uv's version symlink: copy the real tree, never install into uv's own Python
echo "==> standalone CPython: $SRC"
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
mkdir -p "$OUT"
cp -cR "$SRC/" "$OUT/" 2>/dev/null || cp -R "$SRC/" "$OUT/"   # APFS clone when possible
[ -L "$OUT" ] && { echo "refusing: $OUT is a symlink" >&2; exit 1; }
PY="$OUT/bin/python$PY_VER"
rm -f "$OUT/lib/python$PY_VER/EXTERNALLY-MANAGED"

uv pip install --python "$PY" --no-cache \
  "mlx==0.29.3" "numpy==1.26.4" "scipy==1.13.1" "fastapi==0.128.8" "uvicorn==0.39.0" \
  "websockets==12.0" "soundfile==0.13.1" "tokenizers==0.21.1"

# slim: test suites, tk, idle, bytecode caches (regenerated in the user's cache dir if ever needed)
rm -rf "$OUT/lib/python$PY_VER/test" "$OUT/lib/python$PY_VER/idlelib" "$OUT/lib/python$PY_VER/tkinter" \
       "$OUT/lib/python$PY_VER/turtledemo" "$OUT/lib/tcl"* "$OUT/lib/tk"* "$OUT/lib/itcl"* "$OUT/lib/thread"* \
       "$OUT/share" "$OUT/include"
find "$OUT" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "$OUT/lib/python$PY_VER/site-packages" -type d \( -name tests -o -name testing \) -path "*scipy*" -prune -exec rm -rf {} + 2>/dev/null || true

"$PY" -c "import mlx.core as mx, numpy, scipy, fastapi, uvicorn, websockets, soundfile, tokenizers; print('==> ok', mx.__version__, numpy.__version__, scipy.__version__)"
du -sh "$OUT"
