#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-gen-train
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3, de novo generator: train the (fingerprint, formula) -> SMILES decoder on 1 MI210 (scripts/train_generator.py).
# Env: DATA (required, build_generator_data.py output dir), SEED (default 0), HOURS (default 22.5),
# EXTRA_ARGS (model size etc., e.g. "--d-model 384 --n-layers 6 --d-ff 1536"). Output: runs/$ID/generator/{best,last}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:?set DATA to the build_generator_data.py output dir}
OUT="$ROOT/runs/$ID/generator"
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA seed=${SEED:-0} extra=${EXTRA_ARGS:-}"
.venv/bin/python -c "import torch, socket; print('node', socket.gethostname(), 'gpu', torch.cuda.get_device_name(0))"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_generator.py --data "$DATA" --out "$OUT" --seed "${SEED:-0}" --hours "${HOURS:-22.5}" \
  --device cuda ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
