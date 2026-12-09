#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-libonly-audit
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Library-only rows and the "near-exact library match first" rule on the production ranker's out-of-fold scores
# (runs/2250563/oof.parquet joined with the v2h / v3.1 exports): tests, then scripts/lib_only_audit.py.
# Writes reports/lessons/lib_only_audit_$ID.json (new file) and prints the tables.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lib_only_audit.py tests/test_ltr_union_cv.py
.venv/bin/python scripts/lib_only_audit.py --scores "$ROOT/runs/2250563/oof.parquet" \
  --topn v2h="$ROOT/runs/2248731/topn" v31="$ROOT/runs/2248346/topn" \
  --out "reports/lessons/lib_only_audit_$ID.json"
echo "fin=$(date -Is)"
