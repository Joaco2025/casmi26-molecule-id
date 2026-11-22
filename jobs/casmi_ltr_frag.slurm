#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltrfrag
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# OOF G-nopop vs G-nopop + fragmentation features (scripts/train_ltr_frag.py). GEN="dirs" (gen_rows), FRAG="dirs"
# (frag_<variant>.parquet), TAG, EXTRA_ARGS (e.g. "--topn 100"). Models of every config (trained on all honest) go to
# runs/$SLURM_JOB_ID/models/<config>. Output: reports/ltr_frag_${TAG}.json + _rr.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${GEN:?set GEN}" "${FRAG:?set FRAG}" "${TAG:?set TAG}"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) gen=$GEN frag=$FRAG"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_ltr_frag.py --gen $GEN --frag $FRAG --tag "$TAG" --threads "${SLURM_CPUS_PER_TASK:-8}" \
  --save-dir "$OUT/models" --frag-params '{"max_cuts": 3, "ppm": 15.0, "abs_tol": 0.002}' ${EXTRA_ARGS:-}
du -sh "$OUT/models"
echo "fin=$(date -Is)"
