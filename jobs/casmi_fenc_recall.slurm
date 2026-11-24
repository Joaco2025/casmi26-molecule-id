#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fenc-recall
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Measurement (a): the formula-conditioned encoder as candidate selector on harness v3.1, same number of rows as the
# 0.320 base. Steps: (1) predictions per (molecule, formula) over the WHOLE mass window (scripts/predict_fenc.py, CPU),
# (2) predictions of one plain encoder trained with the same exclusions (like-for-like single model), (3)
# scripts/recall_stages_fenc.py against the production encoder and the 4-seed augreg ensemble.
# MODELS (required: "name=fencoder_dir ..."), PAIRS (formulas.parquet of jobs/casmi_fenc_filters.slurm for the same
# seeds; required), SEEDS (default "0 1 2"; 3 and 4 are reserved), PLAIN (default data/artifacts/encoder_augreg_v31_s1),
# LIMIT (smoke). The per-pair probabilities (~4 KB each) go to node-local scratch when there is one, else to
# runs/$ID/scratch; only runs/$ID/recall (small) is the result.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${MODELS:?set MODELS=\"name=dir ...\"}" "${PAIRS:?set PAIRS}"
PLAIN=${PLAIN:-data/artifacts/encoder_augreg_v31_s1}
N=${SLURM_CPUS_PER_TASK:-8}
SCR=""
for base in "${SLURM_TMPDIR:-}" "/scratch/$USER" "/tmp/$USER"; do
  [ -n "$base" ] && mkdir -p "$base/fenc_$ID" 2>/dev/null && { SCR="$base/fenc_$ID"; break; }
done
[ -n "$SCR" ] || { SCR="$ROOT/runs/$ID/scratch"; mkdir -p "$SCR"; }
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
H=""
for s in ${SEEDS:-0 1 2}; do H="$H data/artifacts/holdout_v31_s${s}"; done
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) models=$MODELS pairs=$PAIRS seeds=${SEEDS:-0 1 2} scratch=$SCR limit=${LIMIT:-0}"
df -h "$SCR" | tail -1
export OMP_NUM_THREADS="$N"
F=""
for M in $MODELS; do
  name=${M%%=*}; dir=${M#*=}
  for d in ${dir//,/ }; do [ -s "$d/fencoder.pt" ] || { echo "no fencoder in $d" >&2; exit 1; }; done
  # shellcheck disable=SC2086
  .venv/bin/python scripts/predict_fenc.py --model ${dir//,/ } --holdouts $H --pairs "$PAIRS" --out "$SCR/pred_$name"
  F="$F $name=$SCR/pred_$name"
done
mkdir -p "$SCR/plain"
for s in ${SEEDS:-0 1 2}; do
  .venv/bin/python scripts/predict_encoder.py --model "$PLAIN" --device cpu \
    --queries "data/artifacts/holdout_v31_s${s}/queries.parquet" --out "$SCR/plain/s${s}.parquet"
done
echo "predictions done $(date -Is)"; du -sh "$SCR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# shellcheck disable=SC2086
.venv/bin/python scripts/recall_stages_fenc.py --holdouts $H --fenc $F \
  --enc prod="$ROOT/runs/2247525/enc_pred" ens4=data/artifacts/enc_pred_2248046/v31 s1="$SCR/plain" --ref ens4 \
  --workers "$N" --limit "${LIMIT:-0}" --out "$ROOT/runs/$ID/recall"
echo "fin=$(date -Is)"
