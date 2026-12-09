#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-dreams-fp
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Fine-tune the DreaMS backbone into a spectrum -> Morgan fingerprint predictor (scripts/train_dreams_fp.py) on
# 1 MI210, out of sample for both harness families (exclusion lists of v2h and v3.1).
# Env: EPOCHS (3), BATCH (128), LRB (3e-5), LRH (3e-4), CAP (8), MAX_STEPS (optional, smoke), EXTRA_ARGS.
# Output: runs/$ID/dreams_fp/{best.pt,config.json,history.json} (new dir).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
P="$ROOT/dreams-venv/bin/python"
export PYTHONPATH="$ROOT/external_code/DreaMS-main:$ROOT/pydeps" WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
export MPLCONFIGDIR="/tmp/$USER-$ID/mpl" NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) epochs=${EPOCHS:-3} batch=${BATCH:-128} lrb=${LRB:-3e-5} lrh=${LRH:-3e-4} cap=${CAP:-8} max_steps=${MAX_STEPS:-none} extra=${EXTRA_ARGS:-none}"
# shellcheck disable=SC2086
"$P" scripts/train_dreams_fp.py --out "$ROOT/runs/$ID/dreams_fp" --epochs "${EPOCHS:-3}" --batch "${BATCH:-128}" \
  --lr-backbone "${LRB:-3e-5}" --lr-head "${LRH:-3e-4}" --cap-per-key "${CAP:-8}" \
  ${MAX_STEPS:+--max-steps "$MAX_STEPS"} ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
