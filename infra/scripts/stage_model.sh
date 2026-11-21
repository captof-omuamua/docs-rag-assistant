#!/usr/bin/env bash
# Copies the search model from the owner's local Hugging Face cache into infra/build/hf/,
# so Dockerfile.lambda can bake it into the image. Run once before `docker build`.
set -euo pipefail

MODEL_DIR="models--Qwen--Qwen3-Embedding-0.6B"
SRC="${HF_HOME:-$HOME/.cache/huggingface}/hub/$MODEL_DIR"
DEST="$(dirname "$0")/../build/hf/hub/$MODEL_DIR"

[ -d "$SRC/snapshots" ] || { echo "model not found at $SRC" >&2; exit 1; }

rm -rf "$DEST"
mkdir -p "$DEST"
# snapshots/ holds symlinks into blobs/; -L copies the real files, so blobs/ is not copied twice.
cp -rL "$SRC/snapshots" "$DEST/snapshots"
cp -r "$SRC/refs" "$DEST/refs"
echo "staged $(du -sh "$DEST" | cut -f1) at $DEST"
