#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-gen-eval
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3, de novo generator: CPU evaluation on the local holdouts (scripts/generate_candidates.py gen), 1 thread per
# worker so sec_per_mol is the single-core decoding time (Kaggle has 4 cores).
# Env: MODEL (required, generator dir with generator.pt/json), ARGS (extra `gen` flags; default class 3 with the
# truth formula; realistic: "--classes 1,2,3,4 --formula c3eval --c3-eval runs/2247258/c3_s0.parquet --holdouts
# data/artifacts/holdout_v2h_s0"). Output: runs/$ID/gen_eval/{mols,cands}.parquet + summary.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
MODEL=${MODEL:?set MODEL to a generator dir}
OUT="$ROOT/runs/$ID/gen_eval"
mkdir -p "$OUT"
# Snapshot the model first: a still-training job may overwrite best/ while we read it.
cp -a "$MODEL" "$ROOT/runs/$ID/model" && MODEL="$ROOT/runs/$ID/model"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL args=${ARGS:-}"
# shellcheck disable=SC2086
.venv/bin/python scripts/generate_candidates.py gen --model "$MODEL" --workers "${SLURM_CPUS_PER_TASK:-8}" --threads 1 \
  --out "$OUT" ${ARGS:-}
echo "fin=$(date -Is)"
