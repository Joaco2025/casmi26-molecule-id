#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-lb-v32
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3.2 analysis (scripts/lb_v32.py): public-LB noise of paired differences, 5-point refit of the class
# weights with leave-one-out MAE, scenario table for M2 / G / G-nopop. Output: reports/lb_v32.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python scripts/lb_v32.py --out reports/lb_v32.json
echo "fin=$(date -Is)"
