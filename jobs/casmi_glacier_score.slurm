#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-glacier
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# GLACIER scores of the top candidates of an exported top-N: scripts/glacier_score.py prepare -> ms-pred's
# predict_smis_joint.py (CPU) -> scripts/glacier_score.py score. TOPN (required), PREP_ARGS (e.g. "--limit 5 --top 20"),
# PRED_ARGS (extra predictor flags). Output: runs/$ID/glacier/{labels.tsv,names.json,pred/,scores.parquet}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${TOPN:?set TOPN}"
M="$ROOT/external_code/ms-pred-e2fc3a9"
P="$ROOT/${VENV_NAME:-mspred-venv-b}/bin/python"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}/glacier"
export PYTHONPATH="$M/src" DGLBACKEND=pytorch MPLCONFIGDIR="$ROOT/runs/$SLURM_JOB_ID/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT" "$MPLCONFIGDIR"
# multiprocessing sockets on node-local disk, not the Lustre /hpc/scratch default (it dropped them: 2250609, 2250696)
export TMPDIR=$(mktemp -d "/tmp/casmi_${SLURM_JOB_ID}_XXXX")
N=${SLURM_CPUS_PER_TASK:-8}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) topn=$TOPN prep=${PREP_ARGS:-}"
# shellcheck disable=SC2086
"$P" scripts/glacier_score.py prepare --topn "$TOPN" --out "$OUT" ${PREP_ARGS:-}
echo "prepared $(date -Is)"
# shellcheck disable=SC2086
"$P" "$M/src/ms_pred/glacier/predict_smis_joint.py" --sparse-out --sparse-k 100 \
  --checkpoint "$ROOT/data/external/ms-pred/GLACIER/best.ckpt" --dataset-labels "$OUT/labels.tsv" \
  --save-dir "$OUT/pred" --num-cpu-workers "$N" --batch-size 32 ${PRED_ARGS:-}
echo "predicted $(date -Is)"
"$P" scripts/glacier_score.py score --topn "$TOPN" --dir "$OUT"
echo "fin=$(date -Is)"
