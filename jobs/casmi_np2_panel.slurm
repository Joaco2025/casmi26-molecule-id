#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-np2-panel
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# In-domain class-2 panels (scripts/make_holdout_np2.py): the enveda-np-examples molecules of holdout_v31_s<seed>
# with every library spectrum of their truth hidden -> data/artifacts/holdout_v31np_s<seed> (plain, the public
# notebooks' panel) and holdout_v31nph_s<seed> (also hides library neighbours with Tanimoto >= 0.85).
# SEEDS (default "0 1 2"). New directories only; the script refuses to overwrite. Runs the panel's tests first.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/${SLURM_JOB_ID:?}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/pytest -q tests/test_np2_panel.py tests/test_np2_channels.py
H=""
for s in ${SEEDS:-0 1 2}; do H="$H data/artifacts/holdout_v31_s${s}"; done
# shellcheck disable=SC2086
.venv/bin/python scripts/make_holdout_np2.py --holdouts $H --out-prefix data/artifacts/holdout_v31np_s \
  --honest-prefix data/artifacts/holdout_v31nph_s
echo "fin=$(date -Is)"
