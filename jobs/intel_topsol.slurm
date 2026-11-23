#!/bin/bash
#SBATCH -A p082
#SBATCH -J intel-topsol
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Competitive intel: query the local kaggle-top-solutions library (read-only) for analogous competitions.
# Output: $ROOT/runs/$SLURM_JOB_ID/topsol.md (new dir). No network.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
.venv/bin/python -I jobs/intel_topsol.py vendor/kaggle-top-solutions-and-strategies/data "$OUT/topsol.md"
echo "fin=$(date -Is)"
