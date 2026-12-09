#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-libfeat-tests
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Tests of the library-feature experiments (reports/lessons/lib_features_2026-12-02.md): entropy similarity, the
# per-structure library features, the side join of ltr_union_cv and the PubChem gate. No Lustre caches (numba and
# pytest caches go to /tmp, no .pyc).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
export NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
mkdir -p "$NUMBA_CACHE_DIR"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lib_features.py tests/test_lib_hit_exp.py \
  tests/test_spectra.py tests/test_ltr_union_cv.py tests/test_library.py || echo "PYTEST_FAILED"
echo "fin=$(date -Is)"
