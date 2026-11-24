#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fenc-train
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Formula-conditioned encoder (scripts/train_fenc.py) on 1 MI210, with the d512L6augreg recipe of the plain encoders
# (reports/fase3_encoder_sweep.md) and the v3.1 exclusions, so the model is out of sample on harness v3.1.
# Env: EPOCHS (default 50), SEED (default 1), LR (default 3e-4), FDROP (formula dropout, default 0.15), INIT (optional
# plain encoder dir to start the backbone from), MAX_STEPS (optional, smoke), EXTRA_ARGS (optional).
# The library annotation is computed in memory at start (16 CPUs, a few minutes); nothing but the model is written.
# Output: runs/$ID/fenc/{best,last,history.json} (new dir).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
EXCL=data/artifacts/encoder_excl_v31.json
[ -s "$EXCL" ] || { echo "missing $EXCL" >&2; exit 1; }
OUT="$ROOT/runs/$ID/fenc"
mkdir -p "$OUT"
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) epochs=${EPOCHS:-50} seed=${SEED:-1} lr=${LR:-3e-4} fdrop=${FDROP:-0.15} init=${INIT:-none} max_steps=${MAX_STEPS:-none} extra=${EXTRA_ARGS:-none}"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_fenc.py --library data/artifacts/library --excl "$EXCL" --fps data/artifacts/analogs_val \
  --out "$OUT" --epochs "${EPOCHS:-50}" --batch 512 --lr "${LR:-3e-4}" --cap-per-key 16 --seed "${SEED:-1}" --device cuda \
  --d-model 512 --n-layers 6 --n-heads 8 --d-ff 2048 --dropout 0.2 --weight-decay 0.05 \
  --prec-jitter-mda 5 --mz-jitter-ppm 10 --peak-dropout 0.1 --intensity-noise 0.1 \
  --select-by val_cos --save-last --formula-dropout "${FDROP:-0.15}" --ann-workers "${SLURM_CPUS_PER_TASK:-16}" \
  ${INIT:+--init "$INIT"} ${MAX_STEPS:+--max-steps "$MAX_STEPS"} ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
