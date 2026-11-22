#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-gends
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Generated-candidate LTR rows (scripts/build_ltr_dataset_gen.py) for one variant: VARIANT=std|honest.
# Reads data/artifacts/ltr_data_enc_2247113 (rows), holdout_v2[h]_s0..4, analogs_val, enc_pred_2247113.
# Output: runs/$ID/gen/gen_rows_$VARIANT.parquet + gen_molecules_$VARIANT.parquet. EXTRA_ARGS passed through.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
VARIANT=${VARIANT:?set VARIANT=std or honest}
ENC_PRED=data/artifacts/enc_pred_2247113
OUT="$ROOT/runs/$ID/gen"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) variant=$VARIANT extra=${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
.venv/bin/python scripts/build_ltr_dataset_gen.py --variant "$VARIANT" \
  --enc-pred $ENC_PRED/s0.parquet $ENC_PRED/s1.parquet $ENC_PRED/s2.parquet $ENC_PRED/s3.parquet $ENC_PRED/s4.parquet \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT" ${EXTRA_ARGS:-}
du -sh "$OUT"
echo "fin=$(date -Is)"
