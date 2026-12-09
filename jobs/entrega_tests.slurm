#!/bin/bash
#SBATCH -A p082
#SBATCH -J entrega-tests
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Suite completa sobre el worktree de la rama entrega (layout src/), con el venv de code/.
# Without TESTS, the full suite runs.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/entrega"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"

# shellcheck disable=SC2086
PYTHONPATH=src "$ROOT/code/.venv/bin/python" -c "import casmi, sys; print('casmi desde', casmi.__file__)" || true
"$ROOT/code/.venv/bin/pytest" -q -p no:cacheprovider ${TESTS:-}

echo "fin=$(date -Is)"
