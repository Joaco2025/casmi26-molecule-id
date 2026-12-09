#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-smr-cv
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Out-of-fold production ranker (P1 recipe: v2h + v3.1 production exports, all classes, 500 rounds, seed 0) trained on
# the production exports (--train-topn, --folds-from-train) and scoring the production exports with the single-mode
# molecules replaced by a partial re-export (REPLACE="v2h=<dir> v31=<dir>"; empty = score the production exports:
# the reference). Clean worktree of REF. Output: runs/$ID/cv.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
REF=${REF:-HEAD}
WT="$ROOT/clean_wt_$ID"
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
git worktree add --detach "$WT" "$REF" >/dev/null 2>&1
for p in "$ROOT"/data/*; do
  n=$(basename "$p")
  [ "$n" = external ] || [ -e "$WT/data/$n" ] || ln -s "$p" "$WT/data/$n"
done
cd "$WT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} TMPDIR=/tmp/casmi_clean_$ID
mkdir -p "$TMPDIR"
TOPN="v2h=$ROOT/runs/2248731/topn v31=$ROOT/runs/2248346/topn"
RA=""
if [ -n "${REPLACE:-}" ]; then RA="--replace $REPLACE"; fi
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) replace=${REPLACE:-none}"
# shellcheck disable=SC2086
"$ROOT/code/.venv/bin/python" scripts/ltr_union_cv.py --topn $TOPN --train-topn $TOPN --folds-from-train $RA \
  --model-features data/artifacts/ltr_gen_sel_v1_pop_top100/features.json --threads "${SLURM_CPUS_PER_TASK:-32}" \
  --rounds 500 --recall-at 100 --ref reports/lessons/prod_P1_mix_r500.json --out "$OUT/cv.json"
echo "fin=$(date -Is)"
