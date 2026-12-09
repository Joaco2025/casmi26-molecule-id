#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-mx-overlay
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harm check of a GNPS MULTIPLEX rank-1 overlay on the harness questions behind the production OOF
# (scripts/multiplex_overlay_diag.py). EXT defaults to the MULTIPLEX ingest of job 2250765.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
EXT=${EXT:-$ROOT/runs/2250765/extlib/multiplex.parquet}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) ext=$EXT"
.venv/bin/python scripts/multiplex_overlay_diag.py --ext "$EXT" --scores "$ROOT/runs/2250563/oof.parquet" \
  --library data/artifacts/library --out "reports/lessons/multiplex_overlay_${SLURM_JOB_ID:?}.json" \
  --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "fin=$(date -Is)"
