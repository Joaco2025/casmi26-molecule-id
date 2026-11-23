#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-py
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Small analysis scripts of the repo that must not run on the login node: SCRIPT (required, a file under scripts/),
# ARGS (its arguments). Nothing is written unless the script itself does.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${SCRIPT:?set SCRIPT}"
case "$SCRIPT" in scripts/*.py) ;; *) echo "SCRIPT must be scripts/<name>.py" >&2; exit 1 ;; esac
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) script=$SCRIPT args=${ARGS:-}"
# shellcheck disable=SC2086
.venv/bin/python "$SCRIPT" ${ARGS:-}
echo "fin=$(date -Is)"
