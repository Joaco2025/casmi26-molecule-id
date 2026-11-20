#!/usr/bin/env bash
# Stage kaggle/assets/ for `kaggle datasets create|version -p kaggle/assets --dir-mode zip`.
# Code is copied; large artifacts are hard-linked (same filesystem) or copied.
set -euo pipefail
cd "$(dirname "$0")/.."
A=kaggle/assets
rm -rf "$A/code" "$A/library" "$A/analogs" "$A/candidates.parquet" "$A/SOURCES.md"
mkdir -p "$A/code"
cp -r casmi scripts "$A/code/"
find "$A/code" -name __pycache__ -prune -exec rm -rf {} +
cp data/external/SOURCES.md "$A/SOURCES.md"
mkdir -p "$A/library"
for f in data/artifacts/library/*; do ln "$f" "$A/library/" 2>/dev/null || cp "$f" "$A/library/"; done
if [ -d data/artifacts/analogs_kaggle ]; then   # analog index with ALL library rows (phase 1.5)
  mkdir -p "$A/analogs"
  for f in data/artifacts/analogs_kaggle/*; do ln "$f" "$A/analogs/" 2>/dev/null || cp "$f" "$A/analogs/"; done
fi
ln data/artifacts/candidates.parquet "$A/candidates.parquet" 2>/dev/null || cp data/artifacts/candidates.parquet "$A/"
du -sh "$A"/*
