#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-train-judge
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Isomer judge on 1 MI210 (scripts/train_judge.py). Env: DATA (required, dir of build_judge_data.py shards),
# EPOCHS (default 15), SEED (default 0), EXTRA_ARGS (model/aug flags, --init-encoder DIR, --max-steps N).
# Output: runs/$ID/judge/{best,last,history.json}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${DATA:?set DATA}"
OUT="$ROOT/runs/$ID/judge"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA epochs=${EPOCHS:-15} seed=${SEED:-0} extra=${EXTRA_ARGS:-none}"
.venv/bin/python -c "import torch, socket; print('node', socket.gethostname(), 'gpu', torch.cuda.get_device_name(0))"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_judge.py --data "$DATA" --out "$OUT" --epochs "${EPOCHS:-15}" --seed "${SEED:-0}" \
  --device cuda ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
