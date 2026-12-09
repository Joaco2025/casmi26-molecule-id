#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-train-judge-cpu
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Isomer judge on CPU (scripts/train_judge.py --device cpu, fp32): fallback of jobs/casmi_train_judge.slurm while the
# MI210 nodes hang at HIP init (2026-12-02: jobs 2251742, 2251745, 2251747 hung; amdgpu-hpc-01/02 drained "Kill task
# failed"). Env: DATA (required), EPOCHS (default 2), SEED (default 0), EXTRA_ARGS (e.g. --init-judge DIR --lr 3e-5).
# Output: runs/$ID/judge/{best,last,history.json}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${DATA:?set DATA}"
OUT="$ROOT/runs/$ID/judge"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA epochs=${EPOCHS:-2} seed=${SEED:-0} extra=${EXTRA_ARGS:-none}"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_judge.py --data "$DATA" --out "$OUT" --epochs "${EPOCHS:-2}" --seed "${SEED:-0}" \
  --device cpu ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
