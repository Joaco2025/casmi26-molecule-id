#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fenc-eval
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Measurement (b), evaluation half: re-trained rankers on harness v3.1, paired on the rows of the 0.320 base
# (scripts/eval_fenc_v31.py). VARIANTS (required): "name=model_dir@spec ..." where a spec may use the placeholders
# FENC:<name> (predictions of the fencoder <name> of FENC_MODELS, computed here in scratch) ; REF (default "base").
# FENC_MODELS (optional: "name=fencoder_dir ..."), PAIRS (formulas.parquet of jobs/casmi_fenc_filters.slurm for the
# same seeds; required with FENC_MODELS), SEEDS (default "0 1 2"; 3 and 4 are the reserved confirmation), LIMIT.
# Output: runs/$ID/eval/{molecules.parquet,summary.json} (new dir).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${VARIANTS:?set VARIANTS}"
EP=${EP:-$ROOT/runs/2247525/enc_pred}
N=${SLURM_CPUS_PER_TASK:-8}
SCR=""
for base in "${SLURM_TMPDIR:-}" "/scratch/$USER" "/tmp/$USER"; do
  [ -n "$base" ] && mkdir -p "$base/fenc_$ID" 2>/dev/null && { SCR="$base/fenc_$ID"; break; }
done
[ -n "$SCR" ] || { SCR="$ROOT/runs/$ID/scratch"; mkdir -p "$SCR"; }
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
unset CASMI_SELECT   # the script applies the base selection itself
H=""
E=""
for s in ${SEEDS:-0 1 2}; do H="$H data/artifacts/holdout_v31_s${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) variants=$VARIANTS fenc_models=${FENC_MODELS:-none} seeds=${SEEDS:-0 1 2} scratch=$SCR limit=${LIMIT:-0}"
export OMP_NUM_THREADS="$N"
V="$VARIANTS"
for M in ${FENC_MODELS:-}; do
  name=${M%%=*}; dir=${M#*=}
  : "${PAIRS:?set PAIRS}"
  # shellcheck disable=SC2086
  .venv/bin/python scripts/predict_fenc.py --model ${dir//,/ } --holdouts $H --pairs "$PAIRS" --out "$SCR/pred_$name"
  V=${V//FENC:$name/fenc:$SCR/pred_$name}
done
echo "predictions done $(date -Is)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# shellcheck disable=SC2086
.venv/bin/python scripts/eval_fenc_v31.py --holdouts $H --enc-pred $E --variants $V --ref ${REF:-base} \
  --workers "$N" --limit "${LIMIT:-0}" --out "$ROOT/runs/$ID/eval"
echo "fin=$(date -Is)"
