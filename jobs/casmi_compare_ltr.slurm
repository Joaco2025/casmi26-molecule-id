#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-cmp-ltr
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Paired cluster bootstrap between two OOF runs. Env: DATA, A, B (rr json paths).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
.venv/bin/python scripts/compare_ltr_oof.py --data "${DATA:?}" --a "${A:?}" --b "${B:?}"
