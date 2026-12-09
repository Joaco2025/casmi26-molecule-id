#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-lib-feats
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Experiment 2 of reports/lessons/lib_features_2026-12-02.md: richer library-search features (scripts/lib_features.py)
# as a side table of the honest ens4 exports (v2h runs/2251286/topn, v3.1 runs/2251282/topn; same library, window and
# exclude_rows), joined at load time (ltr_union_cv.py --side; nothing re-exported). Recipe of enc_swap_D (P1 features,
# 500 rounds, bag 3):
#   cand_s0  ens4 + side, seed 0  -> paired with reports/lessons/enc_swap_D_2251291.json (ens4, seed 0, bag 3)
#   ref_s0   ens4 rerun, seed 0   -> noise / determinism control against enc_swap_D
#   ref_s1 / cand_s1  same pair with ranker seed 1 (a second reading of the retraining noise)
# BLIND: ltr_union_cv's all-seed class lines are filtered out of the log; only seeds 0-2 are paired
# (lib_hit_exp.py pair). SMOKE=N: only build the side table for N molecules per family and stop.
# SIDE=<parquet>: skip the build and reuse that side table.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
T=${SLURM_CPUS_PER_TASK:-32}
export NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$T
mkdir -p "$NUMBA_CACHE_DIR"
R="$ROOT/runs"
O="$R/$ID"
mkdir -p "$O"
L=reports/lessons
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
TOPN="v2h=$R/2251286/topn v31=$R/2251282/topn"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) smoke=${SMOKE:-} side=${SIDE:-build}"
if [ -z "${SIDE:-}" ]; then
  SIDE="$O/lib_side.parquet"
  .venv/bin/python scripts/lib_features.py --set v2h="$R/2251286/topn:data/artifacts/holdout_v2h" \
    v31="$R/2251282/topn:data/artifacts/holdout_v31" --workers "$T" ${SMOKE:+--limit "$SMOKE"} --out "$SIDE"
fi
if [ -n "${SMOKE:-}" ]; then echo "fin=$(date -Is) (smoke)"; exit 0; fi
cv() {   # name seed [side]
  # shellcheck disable=SC2086
  .venv/bin/python scripts/ltr_union_cv.py --topn $TOPN --model-features "$F" --threads "$T" --rounds 500 --bag 3 \
    --seed "$2" ${3:+--side "$3"} --out "$L/lib_feats_cv_$1_$ID.json" | grep -v -E '^(v2h|v31):c'
}
cv cand_s0 0 "$SIDE"
cv ref_s0 0
cv ref_s1 1
cv cand_s1 1 "$SIDE"
P() {   # name a b
  # shellcheck disable=SC2086
  .venv/bin/python scripts/lib_hit_exp.py pair --a "$2" --b "$3" --topn $TOPN --seeds ${SEEDS:-0 1 2} \
    --out "$L/lib_feats_pair_$1_${TAG:-s02}_$ID.json"
}
P cand_s0 "$L/enc_swap_D_2251291.json" "$L/lib_feats_cv_cand_s0_$ID.json"
P cand_s1 "$L/lib_feats_cv_ref_s1_$ID.json" "$L/lib_feats_cv_cand_s1_$ID.json"
P noise_s0 "$L/enc_swap_D_2251291.json" "$L/lib_feats_cv_ref_s0_$ID.json"
echo "fin=$(date -Is)"
