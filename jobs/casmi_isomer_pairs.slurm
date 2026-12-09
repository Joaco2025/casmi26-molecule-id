#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-isopairs
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Which judge tells the truth from its best-ranked isomer? Tests of scripts/isomer_pairs.py, then the script on the
# out-of-fold scores of job 2250563 (production ranker) with the saved ICEBERG (MassSpecGym) scores of v3.1 s0-s2.
# Writes reports/lessons/isomer_pairs_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q tests/test_isomer_pairs.py
.venv/bin/python scripts/isomer_pairs.py --scores "$ROOT/runs/2250563/oof.parquet" --workers 16 \
  --iceberg "$ROOT/runs/2248121/iceberg/scores.parquet" "$ROOT/runs/2248139/iceberg/scores.parquet" \
            "$ROOT/runs/2248245/iceberg/scores.parquet" "$ROOT/runs/2248220/iceberg/scores.parquet" \
  --out "reports/lessons/isomer_pairs_$ID.json"
echo "fin=$(date -Is)"
