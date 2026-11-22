#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-small
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Short analysis run of one class-3 script of this repo: SCRIPT=scripts/c3_<name>.py ARGS="...".
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${SCRIPT:?set SCRIPT}"
case "$SCRIPT" in scripts/c3_*.py) ;; *) echo "only scripts/c3_*.py" >&2; exit 2 ;; esac
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) script=$SCRIPT"
# shellcheck disable=SC2086
.venv/bin/python "$SCRIPT" ${ARGS:-}
echo "fin=$(date -Is)"
