#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ice-ft-inten
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# ICEBERG intensity fine-tuning on an in-instrument dataset (ms-pred env, CPU):
#   1. predict_gen.py with GEN (a generator checkpoint, required) over every spectrum of DATA (DAGs, top 100 nodes)
#   2. add_dag_intens.py: attach the true intensities (DATA/subformulae/no_subform.hdf5)
#   3. scripts/iceberg_finetune_inten.py from MassSpecGym's inten_contr checkpoint
# Env: DATA (dataset dir under code/data/artifacts, required), GEN (required unless DAGS), EPOCHS (8), LR (2e-4),
#      DAGS (an existing add_dag_intens.py output: skips steps 1-2).
# Output runs/$ID/{preds,preds_inten.hdf5,inten}. ms-pred resolves datasets as data/spec_datasets/<name> relative to
# its own directory: a symlink is added there (new name only, never replaced).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:?set DATA}
GEN=${GEN:-}
DAGS=${DAGS:-}
[ -n "$GEN$DAGS" ] || { echo "set GEN or DAGS" >&2; exit 1; }
NAME=$(basename "$DATA")
ABS_DATA="$ROOT/code/$DATA"
ABS_GEN=$( [ -n "$GEN" ] && readlink -f "$GEN" || echo none)
MSP="$ROOT/external_code/ms-pred-e2fc3a9"
PY="$ROOT/${VENV_NAME:-mspred-venv-b}/bin/python"
W="$ROOT/data/external/ms-pred/ICEBERG_2.1_msg_all"
R="$ROOT/runs/$ID"
W_CPU=${SLURM_CPUS_PER_TASK:-64}
export DGLBACKEND=pytorch HOME_DGL="$R" MPLCONFIGDIR="$R/mpl"
mkdir -p "$R" "$MPLCONFIGDIR"
# DataLoader workers talk over Unix sockets in TMPDIR; the default (/hpc/scratch, Lustre) dropped them mid-run
# (jobs 2250609, 2250615, 2250696). Keep them on the node-local disk.
export TMPDIR=$(mktemp -d "/tmp/casmi_${ID}_XXXX")
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA gen=$ABS_GEN"
if [ -z "$DAGS" ]; then
mkdir -p "$MSP/data/spec_datasets"
[ -e "$MSP/data/spec_datasets/$NAME" ] || ln -s "$ABS_DATA" "$MSP/data/spec_datasets/$NAME"
t0=$(date +%s)
cd "$MSP"
OMP_NUM_THREADS=1 PYTHONPATH="$MSP/src" "$PY" src/ms_pred/iceberg/predict_gen.py --checkpoint-pth "$ABS_GEN" \
  --dataset-name "$NAME" --dataset-labels labels.tsv --save-dir "$R/preds" --num-cpu-workers "$W_CPU" \
  --batch-size 32 --threshold 0.0 --max-nodes 100 --num-decoys 0
t1=$(date +%s); echo "predict_gen: $((t1 - t0)) s"; ls "$R/preds"
OMP_NUM_THREADS=1 PYTHONPATH="$MSP/src" "$PY" data_scripts/dag/add_dag_intens.py --pred-dag-path "$R/preds/tree_preds.hdf5" \
  --true-dag-path "$ABS_DATA/subformulae/no_subform.hdf5" --out-dag-path "$R/preds_inten.hdf5" --num-workers "$W_CPU"
t2=$(date +%s); echo "add_dag_intens: $((t2 - t1)) s"
DAGS="$R/preds_inten.hdf5"
else t2=$(date +%s); fi
cd "$ROOT/code"
OMP_NUM_THREADS=$W_CPU PYTHONPATH="$MSP/src" "$PY" scripts/iceberg_finetune_inten.py --data "$ABS_DATA" \
  --dags "$DAGS" --init "$W/inten_contr/best.ckpt" --save-dir "$R/inten" --epochs "${EPOCHS:-8}" \
  --lr "${LR:-2e-4}" --workers 8
t3=$(date +%s); echo "finetune_inten: $((t3 - t2)) s"
echo "fin=$(date -Is)"
