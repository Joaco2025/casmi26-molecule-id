#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fragv31
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3.1: G-nopop vs G-nopop + fragmentation features (scripts/eval_frag_v31.py) on holdout_v31_s0..4.
# MODELS="G-nopop-v1=data/artifacts/ltr_gen_v1_g_nopop G-nopop=runs/X/models/g_nopop ..." (required), TAG,
# EXTRA_ARGS (e.g. "--limit 3", "--baselines G-nopop-v1 G-nopop"). Encoder predictions of the v3.1 queries: the
# ones job 2247525 made with data/artifacts/encoder (EP to override). Output: reports/frag_v31_${TAG}.json + _rows.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODELS:?set MODELS}" "${TAG:?set TAG}"
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
H=""
for s in 0 1 2 3 4; do H="$H data/artifacts/holdout_v31_s${s}"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) models=$MODELS"
# shellcheck disable=SC2086
.venv/bin/python scripts/eval_frag_v31.py --holdouts $H \
  --enc-pred "$EP"/s0.parquet "$EP"/s1.parquet "$EP"/s2.parquet "$EP"/s3.parquet "$EP"/s4.parquet \
  --models $MODELS --workers "${SLURM_CPUS_PER_TASK:-8}" --tag "$TAG" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
