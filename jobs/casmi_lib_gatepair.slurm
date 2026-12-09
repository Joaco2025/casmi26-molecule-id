#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-lib-gatepair
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Follow-up of experiment 2 (reports/lessons/lib_features_2026-12-02.md): gated ranker, fixed beforehand = reference
# (ens4) order when the molecule's best lib_cos >= 0.80, the order of the ranker with the new library features below.
# No retraining: per-molecule rr of the existing out-of-fold runs of job 2252328 (seed-0 pair against enc_swap_D, seed-1
# pair against ref_s1). SEEDS default 0 1 2 (selection); 3 4 only once, and only if the fixed rule passes.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
SEEDS=${SEEDS:-0 1 2}
TAG=${TAG:-s02}
export NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
mkdir -p "$NUMBA_CACHE_DIR"
R="$ROOT/runs"
L=reports/lessons
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) seeds=$SEEDS"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lib_hit_exp.py
# shellcheck disable=SC2086
.venv/bin/python scripts/lib_hit_exp.py gatepair --topn v2h="$R/2251286/topn" v31="$R/2251282/topn" --tau 0.80 \
  --pairs s0="$L/enc_swap_D_2251291.json,$L/lib_feats_cv_cand_s0_2252328.json" \
          s1="$L/lib_feats_cv_ref_s1_2252328.json,$L/lib_feats_cv_cand_s1_2252328.json" \
  --seeds $SEEDS --out "$L/lib_feats_gated_${TAG}_$ID.json"
echo "fin=$(date -Is)"
