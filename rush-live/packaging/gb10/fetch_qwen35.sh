#!/usr/bin/env bash
# Qwen3.5-0.8B at the exact revision Rush Live was validated with, straight from Hugging Face (no upload from the Mac).
set -euo pipefail
REV=2fc06364715b967f1860aea9cf38778875588b17
DST="$HOME/rush-models/staging/Qwen3.5-0.8B"
mkdir -p "$DST"
for f in config.json model.safetensors.index.json tokenizer_config.json chat_template.jinja merges.txt vocab.json tokenizer.json model.safetensors-00001-of-00001.safetensors; do
  if [ -f "$DST/$f" ]; then echo "have $f"; continue; fi
  echo "get $f $(date +%T)"
  curl -L --fail --retry 8 --retry-delay 5 --retry-all-errors -C - -sS -o "$DST/$f.part" "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/$REV/$f"
  mv "$DST/$f.part" "$DST/$f"
done
cd "$DST" && sha256sum * > ../Qwen3.5-0.8B.SHA256SUMS && echo "DONE $(date +%T)"
