#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-tests
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Runs pytest with the project venv (.venv). Optional selector: TESTS='tests/test_x.py -k foo' sbatch jobs/casmi_tests.slurm
# Without TESTS, the full suite runs.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"

# shellcheck disable=SC2086
.venv/bin/pytest -q ${TESTS:-}

echo "fin=$(date -Is)"
