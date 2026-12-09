#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-lib-gate
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Experiment 1 of reports/lessons/lib_features_2026-12-02.md, no retraining: on the out-of-fold order of ens4
# (runs/2251291/oof_D.parquet, rows aligned with the honest exports v2h 2251286 / v3.1 2251282), in the molecules whose
# best library cosine is >= tau (0.90, 0.95) the PubChem-only candidates (in_coconut 0, is_generated 0, lib_cos 0) go
# last. Paired v3.2 / per class / hit080 strata on SEEDS only (default 0 1 2: selection; 3 4 = confirmation, run once
# and only if the rule passes: delta >= +0.002 with CI lo > 0 and no harm in c1 / c2 popular).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
SEEDS=${SEEDS:-0 1 2}
TAG=${TAG:-s02}
export NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$NUMBA_CACHE_DIR"
R="$ROOT/runs"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) seeds=$SEEDS"
# shellcheck disable=SC2086
.venv/bin/python scripts/lib_hit_exp.py gate --oof "$R/2251291/oof_D.parquet" \
  --topn v2h="$R/2251286/topn" v31="$R/2251282/topn" --taus 0.90 0.95 --seeds $SEEDS \
  --ref reports/lessons/enc_swap_D_2251291.json --out "reports/lessons/lib_gate_${TAG}_$ID.json"
echo "fin=$(date -Is)"
