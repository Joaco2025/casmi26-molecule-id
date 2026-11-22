#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-genpar
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Parity of the ltr_gen inference path (casmi.gen_rank.rank_molecule_gen, used by infer.py) with the dataset path
# (scripts/check_gen_parity.py) on holdout_v2h_s0. MODEL=dir (LTRModel with GEN features), TAG, EXTRA_ARGS.
# Output: reports/gen_parity_${TAG}.json; exit 1 if any molecule differs.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODEL:?set MODEL}" "${TAG:?set TAG}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EP=data/artifacts/enc_pred_2247113
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL"
# shellcheck disable=SC2086
.venv/bin/python scripts/check_gen_parity.py --model "$MODEL" --enc-pred $EP/s0.parquet \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --tag "$TAG" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
