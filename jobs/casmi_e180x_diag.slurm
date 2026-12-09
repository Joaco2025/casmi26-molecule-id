#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-e180x-diag
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# E180X diagnostic on the production engine-1 OOF scores (scripts/e180x_diag.py): share of rank-1 answers that are
# synthetic-library-only structures outside COCONUT, and the harness delta of sending them to the bottom.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
SCORES=${SCORES:-$ROOT/runs/2250563/oof.parquet}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) scores=$SCORES"
.venv/bin/python scripts/e180x_diag.py --scores "$SCORES" --library data/artifacts/library \
  --candidates data/artifacts/candidates.parquet --out "reports/lessons/e180x_diag_${SLURM_JOB_ID:?}.json"
echo "fin=$(date -Is)"
