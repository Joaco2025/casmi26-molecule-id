#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-libfeats-oof
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Out-of-fold order of the library-features candidate (reports/lessons/libfeats_candidate_2026-12-03.md): ens4 recipe
# (P1 features, 500 rounds, bag of 3, seed 0, 5 folds) + the 6 library features of runs/2252328/lib_side.parquet
# without lib_nspec. Same command as lib_feats2_cv_nocnt_s0_2252711 plus --dump-scores (training is deterministic:
# the pair against that JSON must give 0.0000), so the head stage can be rebuilt on it (jobs/casmi_head_ens4.slurm
# SCORES=runs/$ID/oof_L.parquet). Writes runs/$ID/oof_L.parquet and reports/lessons/libfeats_cv_s0_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
T=${SLURM_CPUS_PER_TASK:-32}
export NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$T
mkdir -p "$NUMBA_CACHE_DIR"
R="$ROOT/runs"
L=reports/lessons
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
SIDE="$R/2252328/lib_side.parquet"
TOPN="v2h=$R/2251286/topn v31=$R/2251282/topn"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
# shellcheck disable=SC2086
.venv/bin/python scripts/ltr_union_cv.py --topn $TOPN --model-features "$F" --threads "$T" --rounds 500 --bag 3 \
  --seed 0 --side "$SIDE" --drop lib_nspec --out "$L/libfeats_cv_s0_$ID.json" \
  --dump-scores "$R/$ID/oof_L.parquet" --dump-cols enc_cos,enc_tani
# shellcheck disable=SC2086
.venv/bin/python scripts/lib_hit_exp.py pair --a "$L/lib_feats2_cv_nocnt_s0_2252711.json" \
  --b "$L/libfeats_cv_s0_$ID.json" --topn $TOPN --seeds 0 1 2 3 4 --out "$L/libfeats_determinism_$ID.json" | head -5
echo "fin=$(date -Is)"
