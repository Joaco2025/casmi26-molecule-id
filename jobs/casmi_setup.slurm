#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-setup
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Offline environment for the CASMI26 code: venv from the portable Python + wheelhouse in $ROOT/bundle
# (staged from the laptop with deploy/yuca/stage_bundle.sh + push_payload.sh). No network access needed.
set -euo pipefail
ROOT=${CASMI_ROOT:-/lustre/proyectos/p082/casmi26}
B="$ROOT/bundle"
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"

export UV_CACHE_DIR="$ROOT/.uv-cache" UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1
[ -e data ] || ln -s "$ROOT/data" data
(cd "$B" && sha256sum -c --quiet wheelhouse.sha256)
"$B/bin/uv" venv .venv --python "$B/python/bin/python3.12" --allow-existing
"$B/bin/uv" pip install --python .venv/bin/python --offline --no-index --find-links "$B/wheelhouse" \
  -r deploy/yuca/requirements.txt
.venv/bin/python -c "import rdkit, numba, duckdb, pyarrow; print('rdkit', rdkit.__version__)"
.venv/bin/pytest -q

echo "fin=$(date -Is)"
