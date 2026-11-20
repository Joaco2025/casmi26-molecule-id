#!/usr/bin/env bash
# LAPTOP (needs rsync): bring phase-1 results back from yuca (validation reports always; with `pool`, also the full candidate
# pool ~5 GB so it can be uploaded to Kaggle from the laptop, since yuca cannot reach the Kaggle API).
# Usage: deploy/yuca/pull_results.sh [pool]
set -euo pipefail
cd "$(dirname "$0")/../.."
HOST=${YUCA_HOST:-yuca}
ROOT=${CASMI_ROOT:-/lustre/home/jcastro/casmi26}   # remote path: never expand $HOME on the laptop
mkdir -p reports/yuca
rsync -ah "$HOST:$ROOT/runs/" reports/yuca/ --include='*/' --include='*.json' --include='*.txt' --include='*.log' --exclude='*'
if [ "${1:-}" = pool ]; then
  mkdir -p data/artifacts
  rsync -ah --info=progress2 "$HOST:$ROOT/data/artifacts/candidates.parquet" data/artifacts/candidates_full.parquet
  echo "full pool at data/artifacts/candidates_full.parquet (rename to candidates.parquet before stage_kaggle_assets.sh)"
fi
