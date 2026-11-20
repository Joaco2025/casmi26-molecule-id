#!/usr/bin/env bash
# Stage a Kaggle dataset directory for `kaggle datasets create|version -p <dir> --dir-mode zip`.
#
# Usage: scripts/stage_kaggle_assets.sh [VERSION]
#   VERSION  name of the new directory under kaggle/assets/ (default: v<YYYYmmdd-HHMMSS>).
# Never deletes anything: it stages into a FRESH directory kaggle/assets/<VERSION> and fails if it already exists.
# Code is copied (without __pycache__/*.pyc); large artifacts are hard-linked (same filesystem) or copied.
# Staged: dataset-metadata.json, code/ (casmi, scripts), SOURCES.md, library/, analogs/ (AnalogIndex files only, phase 1.5),
# candidates.parquet (from $CANDIDATES, default data/artifacts/candidates.parquet). Prints the staged path; use it as `-p` for kaggle.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:-v$(date +%Y%m%d-%H%M%S)}
A=kaggle/assets/$V
CANDIDATES=${CANDIDATES:-data/artifacts/candidates.parquet}   # e.g. CANDIDATES=data/artifacts/candidates_reduced.parquet
[ -s "$CANDIDATES" ] || { echo "ERROR: candidate pool $CANDIDATES not found" >&2; exit 1; }
if [ -e "$A" ]; then echo "ERROR: $A already exists; pick another VERSION (this script never deletes)" >&2; exit 1; fi
mkdir -p "$A/code" "$A/library"
rsync -a --exclude '__pycache__' --exclude '*.pyc' casmi scripts "$A/code/"
cp data/external/SOURCES.md "$A/SOURCES.md"
cp kaggle/assets/dataset-metadata.json "$A/"
for f in data/artifacts/library/*; do ln "$f" "$A/library/" 2>/dev/null || cp "$f" "$A/library/"; done
if [ -d data/artifacts/analogs_kaggle ]; then   # AnalogIndex only; fps.npy / fps_ik.parquet are not used by inference
  mkdir -p "$A/analogs"
  for n in vec.npy keys.parquet rows.npy rows_ptr.npy n_rows.npy; do
    ln "data/artifacts/analogs_kaggle/$n" "$A/analogs/" 2>/dev/null || cp "data/artifacts/analogs_kaggle/$n" "$A/analogs/"
  done
fi
ln "$CANDIDATES" "$A/candidates.parquet" 2>/dev/null || cp "$CANDIDATES" "$A/candidates.parquet"
du -sh "$A"/*
echo "staged: $A"
