#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="$ROOT/data/raw"
mkdir -p "$RAW_DIR"

# Full UTKFace dataset (23,705 images) hosted on HuggingFace:
# https://huggingface.co/datasets/nu-delta/utkface
BASE="https://huggingface.co/datasets/nu-delta/utkface/resolve/main/data"
for i in 0 1 2; do
  f="train-0000${i}-of-00003.parquet"
  curl -sS -L --retry 3 --retry-delay 5 \
    -o "$RAW_DIR/$f" "$BASE/$f"
done

echo "Downloaded full UTKFace parquet files to $RAW_DIR"
ls -lh "$RAW_DIR"
