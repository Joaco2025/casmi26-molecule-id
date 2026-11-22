#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-train-encoder
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2, Task 9: train the peak-transformer encoder (spectrum -> 2048 Morgan bits) on 1 MI210.
# Env: EPOCHS (default 20), SEED (default 0), MAX_STEPS (optional, pilot), THRESHOLD (default 0.85),
# EXTRA_ARGS (optional extra train_encoder.py flags). Output: runs/$ID/encoder/{best,history.json}.
# Step 0 (idempotent): data/artifacts/encoder_excl.json is generated only if absent; if present with a different
# threshold the job aborts (never overwrites).
# EXCL (optional): another exclusions file (e.g. data/artifacts/encoder_excl_v31.json). It must already exist; it is
# reused as is (threshold checked), never generated or overwritten.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
EPOCHS=${EPOCHS:-20}
THRESHOLD=${THRESHOLD:-0.85}
DEFAULT_EXCL=data/artifacts/encoder_excl.json
EXCL=${EXCL:-$DEFAULT_EXCL}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) epochs=$EPOCHS seed=${SEED:-0} max_steps=${MAX_STEPS:-none} excl=$EXCL extra=${EXTRA_ARGS:-none}"

if [ "$EXCL" != "$DEFAULT_EXCL" ] && [ ! -s "$EXCL" ]; then
  echo "EXCL=$EXCL does not exist; only the default file is ever generated" >&2; exit 1
fi
if [ -s "$EXCL" ]; then
  .venv/bin/python -c "import json,sys; t=json.load(open(sys.argv[1]))['threshold']; sys.exit(0 if abs(t-float(sys.argv[2]))<1e-9 else 1)" \
    "$EXCL" "$THRESHOLD" || { echo "$EXCL exists with a different threshold; refusing to overwrite" >&2; exit 1; }
  echo "exclusions: reuse $EXCL"
else
  .venv/bin/python scripts/encoder_exclusions.py --holdouts holdout_v2_s0 holdout_v2_s1 holdout_v2_s2 holdout_v2_s3 holdout_v2_s4 \
    --fps data/artifacts/analogs_val --threshold "$THRESHOLD" --out "$EXCL"
fi

OUT="$ROOT/runs/$ID/encoder"
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
.venv/bin/python -c "import torch, socket; print('node', socket.gethostname(), 'gpu', torch.cuda.get_device_name(0))"
.venv/bin/python scripts/train_encoder.py --library data/artifacts/library --excl "$EXCL" --fps data/artifacts/analogs_val \
  --out "$OUT" --epochs "$EPOCHS" --batch 512 --lr 3e-4 --cap-per-key 16 --seed "${SEED:-0}" --device cuda \
  ${MAX_STEPS:+--max-steps "$MAX_STEPS"} ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
