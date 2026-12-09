#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-massleak-seed
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Retrain-noise reference for reports/lessons/mass_leak_2026-11-30.md: the production out-of-fold ranker on the raw
# exports (same folds, features, 500 rounds) with only the LightGBM seed changed, paired against the production OOF
# (raw) and against the clean retrain of job MASSLEAK (default 2251145), per class and in v3.2. (ltr_union_cv.py
# --params seed=... does not work for this: train_lambdarank's seed argument overrides it.)
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
ML=${MASSLEAK:-2251145}
SEEDN=${SEEDN:-1}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) massleak=$ML seed=$SEEDN"
.venv/bin/python scripts/mass_leak_audit.py seednoise --topn v2h="$ROOT/runs/2248731/topn" v31="$ROOT/runs/2248346/topn" \
  --model-features data/artifacts/ltr_gen_sel_v1_pop_top100/features.json --model-seed "$SEEDN" --threads 32 \
  --per-molecule "$ROOT/runs/$ML/oof_per_molecule.parquet" --scores "$ROOT/runs/$ML/oof_scores.parquet" \
  --out "reports/lessons/mass_leak_seednoise_s${SEEDN}_$ID.json"
echo "fin=$(date -Is)"
