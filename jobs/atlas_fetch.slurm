#!/bin/bash
#SBATCH -A p082
#SBATCH -J atlas-fetch
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# ICEBERG-atlas predictions for the top candidates of an exported top-N (scripts/atlas_fetch.py): public
# per-structure endpoint, one request per second, no account, TLS verified. Stage 1 approved by the user on
# 2026-11-24. TOPN (required), OUT (default data/external/iceberg_atlas/stage1; resumable, parts never rewritten),
# EXTRA_ARGS (e.g. "--seeds 0 --classes 5 --top 50"). Runs the atlas unit tests first.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${TOPN:?set TOPN}"
OUT=${OUT:-data/external/iceberg_atlas/stage1}
T=$(mktemp -d "${TMPDIR:-/tmp}/atlas_fetch_XXXXXX")
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) topn=$TOPN out=$OUT extra=${EXTRA_ARGS:-}"
.venv/bin/pytest -q tests/test_atlas.py
# shellcheck disable=SC2086
.venv/bin/python scripts/atlas_fetch.py --topn "$TOPN" --out "$OUT" --tmp "$T" ${EXTRA_ARGS:-}
du -sh "$OUT" | cut -f1
echo "fin=$(date -Is)"
