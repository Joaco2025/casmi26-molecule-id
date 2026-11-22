#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-ltrgen
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# OOF LambdaRank pool vs pool+generated (scripts/train_ltr_gen.py). GEN="runs/A/gen runs/B/gen" (dirs with
# gen_rows_<variant>.parquet), TAG=name, FINAL=dir (optional; saved only if honest lb_v3 CI lo > 0), EXTRA_ARGS.
# Output: reports/ltr_gen_${TAG}.json + _rr.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${GEN:?set GEN}" "${TAG:?set TAG}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) gen=$GEN final=${FINAL:-}"
FIN=()
if [ -n "${FINAL:-}" ]; then FIN=(--final "$FINAL"); fi
# shellcheck disable=SC2086
.venv/bin/python scripts/train_ltr_gen.py --gen $GEN --tag "$TAG" --threads "${SLURM_CPUS_PER_TASK:-8}" "${FIN[@]}" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
