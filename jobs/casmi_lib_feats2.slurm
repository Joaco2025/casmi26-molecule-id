#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-lib-feats2
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Last variant of experiment 2 (reports/lessons/lib_features_2026-12-02.md, "negative evidence" section).
#  1. Permutation importance (informative): the seed-0 ranker with the new features (deterministic: same model as
#     lib_feats_cv_cand_s0_2252328, checked by pairing), each new group permuted inside the molecule; s0-2 only.
#  2. Fixed variant: new features minus lib_nspec (missing similarities stay 0, so "library, no match" and "no
#     library" look the same except through the similarity value). Seeds 0 and 1, paired with the references of job
#     2252328, plain and gated at best lib_cos 0.80.
# BLIND: all-seed class lines of ltr_union_cv are filtered from the log; SEEDS (default 0 1 2) are the only ones
# paired. CONFIRM=<id of the first run>: no training, only the s3-4 reading (SEEDS 3 4) of that run's JSONs.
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
SEEDS=${SEEDS:-0 1 2}
TAG=${TAG:-s02}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) seeds=$SEEDS confirm=${CONFIRM:-}"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lib_hit_exp.py tests/test_lib_features.py tests/test_ltr_union_cv.py
X=${CONFIRM:-$ID}
if [ -z "${CONFIRM:-}" ]; then
  cv() {   # name seed extra-args...
    local n=$1 s=$2; shift 2
    # shellcheck disable=SC2086
    .venv/bin/python scripts/ltr_union_cv.py --topn $TOPN --model-features "$F" --threads "$T" --rounds 500 --bag 3 \
      --seed "$s" --side "$SIDE" "$@" --out "$L/lib_feats2_cv_${n}_$ID.json" | grep -v -E '^(v2h|v31):c'
  }
  cv perm_s0 0 --permute --perm-groups 'ent=lib_ent_max+lib_ent_mean+lib_ent_2nd,cos256=lib_cos256_max,mcos=lib_mcos_max,adduct=lib_same_adduct,nspec=lib_nspec'
  # shellcheck disable=SC2086
  .venv/bin/python scripts/lib_hit_exp.py pair --a "$L/lib_feats_cv_cand_s0_2252328.json" \
    --b "$L/lib_feats2_cv_perm_s0_$ID.json" --topn $TOPN --seeds 0 1 2 --out "$L/lib_feats2_determinism_$ID.json" | head -3
  # shellcheck disable=SC2086
  .venv/bin/python scripts/lib_hit_exp.py perm --run "$L/lib_feats2_cv_perm_s0_$ID.json" --topn $TOPN --seeds 0 1 2 \
    --out "$L/lib_feats2_perm_s02_$ID.json"
  cv nocnt_s0 0 --drop lib_nspec
  cv nocnt_s1 1 --drop lib_nspec
fi
if [ -z "${CONFIRM:-}" ]; then   # the gated variant failed in s0-2 (2252711): its s3-4 stay sealed
  # shellcheck disable=SC2086
  .venv/bin/python scripts/lib_hit_exp.py gatepair --topn $TOPN --tau 0.80 --seeds $SEEDS \
    --pairs s0="$L/enc_swap_D_2251291.json,$L/lib_feats2_cv_nocnt_s0_$X.json" \
            s1="$L/lib_feats_cv_ref_s1_2252328.json,$L/lib_feats2_cv_nocnt_s1_$X.json" \
    --out "$L/lib_feats2_gated_${TAG}_$ID.json"
fi
for s in 0 1; do
  A="$L/enc_swap_D_2251291.json"; [ "$s" = 1 ] && A="$L/lib_feats_cv_ref_s1_2252328.json"
  # shellcheck disable=SC2086
  .venv/bin/python scripts/lib_hit_exp.py pair --a "$A" --b "$L/lib_feats2_cv_nocnt_s${s}_$X.json" --topn $TOPN \
    --seeds $SEEDS --out "$L/lib_feats2_pair_nocnt_s${s}_${TAG}_$ID.json"
done
echo "fin=$(date -Is)"
