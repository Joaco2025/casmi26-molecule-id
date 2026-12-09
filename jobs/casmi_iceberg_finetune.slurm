#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ice-ft
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Fine-tune ICEBERG's fragment generator (MassSpecGym checkpoint) on an in-instrument dataset
# (scripts/iceberg_finetune_gen.py, ms-pred env, CPU). Env: DATA (dataset dir, required), INIT (start checkpoint,
# default MassSpecGym gen), EPOCHS (10), LR (2e-4),
# LIMIT (fraction of train batches per epoch, 1.0), BATCH (32). Output: runs/$ID/gen (best.ckpt, result.json).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:?set DATA}
MSP="$ROOT/external_code/ms-pred-e2fc3a9"
INIT=${INIT:-$ROOT/code/data/external/ms-pred/ICEBERG_2.1_msg_all/gen/best.ckpt}
[ -s "$INIT" ] || { echo "missing $INIT" >&2; exit 1; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
# DataLoader sockets on node-local disk, not the Lustre /hpc/scratch default (it dropped them: 2250609, 2250696).
export TMPDIR=$(mktemp -d "/tmp/casmi_${ID}_XXXX")
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA"
PYTHONPATH="$MSP/src" "$ROOT/${VENV_NAME:-mspred-venv-b}/bin/python" scripts/iceberg_finetune_gen.py --data "$DATA" \
  --init "$INIT" --save-dir "$ROOT/runs/$ID/gen" --epochs "${EPOCHS:-10}" --lr "${LR:-2e-4}" \
  --limit-train-batches "${LIMIT:-1.0}" --batch-size "${BATCH:-32}" --workers 8
echo "fin=$(date -Is)"
