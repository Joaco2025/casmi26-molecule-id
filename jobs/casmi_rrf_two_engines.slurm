#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-rrf2
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# First reading of "second engine + reciprocal-rank fusion" (scripts/rrf_two_engines.py): the production ranker out of
# fold (runs/2250563/oof.parquet) fused by identity with lists built from one existing export signal each.
# Reads runs/2250563, runs/2248346/topn, runs/2248731/topn. Writes only reports/lessons/rrf_two_engines_<job>.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q tests/test_rrf_two_engines.py
# shellcheck disable=SC2086
.venv/bin/python scripts/rrf_two_engines.py --scores "$ROOT/runs/2250563/oof.parquet" \
  --topn "v31=$ROOT/runs/2248346/topn" "v2h=$ROOT/runs/2248731/topn" \
  --out "reports/lessons/rrf_two_engines_$ID.json" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
