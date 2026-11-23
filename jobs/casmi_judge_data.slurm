#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-judge-data
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Isomer judge training lists (scripts/build_judge_data.py): truth + same-formula decoys of the pool per library
# identity, with fragment annotations. Env: EXCL (default data/artifacts/encoder_excl_v31.json), EXTRA_ARGS
# (e.g. "--limit 2000"), OUT (default runs/$ID/judge_data; shards are never overwritten).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
EXCL=${EXCL:-data/artifacts/encoder_excl_v31.json}
OUT=${OUT:-$ROOT/runs/$ID/judge_data}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) excl=$EXCL out=$OUT extra=${EXTRA_ARGS:-none}"
# shellcheck disable=SC2086
.venv/bin/python scripts/build_judge_data.py --excl "$EXCL" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
