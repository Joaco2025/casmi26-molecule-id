#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-iceberg
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# ICEBERG scores of the top candidates of an exported top-N (scripts/iceberg_score.py) with the ms-pred environment.
# TOPN (required: dir of export_topn_v31.py or of scripts/iceberg_oof_cands.py), EXTRA_ARGS (e.g. "--limit 5 --top 20"),
# GEN_CKPT / INTEN_CKPT (default: the MassSpecGym checkpoints; e.g. a timsTOF fine-tune). Output: runs/$ID/iceberg.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${TOPN:?set TOPN}"
W="$ROOT/data/external/ms-pred/ICEBERG_2.1_msg_all"
export PYTHONPATH="$ROOT/external_code/ms-pred-e2fc3a9/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
export HOME_DGL="$ROOT/runs/${SLURM_JOB_ID:?}" MPLCONFIGDIR="$ROOT/runs/$SLURM_JOB_ID/mpl"
mkdir -p "$ROOT/runs/$SLURM_JOB_ID/iceberg" "$MPLCONFIGDIR"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) topn=$TOPN gen=${GEN_CKPT:-msg} inten=${INTEN_CKPT:-msg} extra=${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
"$ROOT/${VENV_NAME:-mspred-venv-b}/bin/python" scripts/iceberg_score.py --topn "$TOPN" --gen-ckpt "${GEN_CKPT:-$W/gen/best.ckpt}" \
  --inten-ckpt "${INTEN_CKPT:-$W/inten_contr/best.ckpt}" --out "$ROOT/runs/$SLURM_JOB_ID/iceberg/scores.parquet" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
