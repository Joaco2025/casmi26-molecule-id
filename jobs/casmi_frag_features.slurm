#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-frag
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# In-silico fragmentation features (scripts/frag_features.py) for the LTR-gen rows (pool top-500 + generated).
# GEN="dir ..." (gen_rows_<variant>.parquet dirs), VARIANTS (default std,honest), EXTRA_ARGS (e.g. "--limit 25").
# Output: runs/$SLURM_JOB_ID/frag/frag_<variant>.parquet + frag_molecules_<variant>.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) gen=${GEN:-} extra=${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
.venv/bin/python scripts/frag_features.py --gen ${GEN:-} --variants "${VARIANTS:-std,honest}" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT/frag" ${EXTRA_ARGS:-}
du -sh "$OUT/frag"
echo "fin=$(date -Is)"
