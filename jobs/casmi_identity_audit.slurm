#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-idaudit
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Identity audit (scripts/identity_audit.py, reports/lessons/identity_audit_2026-11-29.md): (1) its tests, (2) the
# RDKit version of the venv, (3) twin / tie / short-list / exclusion statistics on the v2h + v3.1 exports and the
# out-of-fold scores of job 2250563, plus identity-merged copies of the exports, (4) class-3 pool windows, library
# exclusions, library twins vs pool keys, train precursor ppm, (5) real submission files, (6) the out-of-fold ranker
# of the ceiling job retrained on the original exports (reproduction) and on the merged ones (M1: pool + library
# twins, M2: also generated twins), (7) one combined JSON. Writes only under runs/$ID/ and reports/lessons/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
PY=.venv/bin/python
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_identity_audit.py
$PY -c "import rdkit, sys; print('rdkit', rdkit.__version__, 'python', sys.version.split()[0])"

V2H="$ROOT/runs/2248731/topn"
V31="$ROOT/runs/2248346/topn"
$PY scripts/identity_audit.py exports --topn v2h="$V2H" v31="$V31" --oof "$ROOT/runs/2250563/oof.parquet" \
  --merged-dir "$OUT/merged" --per-molecule "$OUT/per_molecule.parquet" --workers 32 --out "$OUT/exports.json" \
  || echo "STEP exports FAILED"

H2=data/artifacts/holdout_v2h_s0,data/artifacts/holdout_v2h_s1,data/artifacts/holdout_v2h_s2,data/artifacts/holdout_v2h_s3,data/artifacts/holdout_v2h_s4
H3=data/artifacts/holdout_v31_s0,data/artifacts/holdout_v31_s1,data/artifacts/holdout_v31_s2,data/artifacts/holdout_v31_s3,data/artifacts/holdout_v31_s4
$PY scripts/identity_audit.py pool --holdouts v2h="$H2" v31="$H3" --workers 24 --out "$OUT/pool.json" \
  || echo "STEP pool FAILED"

$PY scripts/identity_audit.py subs --csv "$ROOT/runs/*/kernel_output/submission*.csv" --workers 32 \
  --out "$OUT/subs.json" || echo "STEP subs FAILED"

FEATS=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
LTR_ARGS="--model-features $FEATS --threads 32 --rounds 500"
$PY scripts/ltr_union_cv.py --topn v2h="$V2H" v31="$V31" $LTR_ARGS \
  --ref reports/lessons/ceiling_cv_2250563.json --out "$OUT/ltr_base.json" || echo "STEP ltr_base FAILED"
for M in M1 M2; do
  if [ -d "$OUT/merged/${M}_v2h" ]; then
    $PY scripts/ltr_union_cv.py --topn v2h="$OUT/merged/${M}_v2h" v31="$OUT/merged/${M}_v31" $LTR_ARGS \
      --ref "$OUT/ltr_base.json" --out "$OUT/ltr_$M.json" || echo "STEP ltr_$M FAILED"
  fi
done

$PY scripts/identity_audit.py combine --job "$ID" \
  --parts exports="$OUT/exports.json" pool="$OUT/pool.json" subs="$OUT/subs.json" \
  --ltr base="$OUT/ltr_base.json" M1="$OUT/ltr_M1.json" M2="$OUT/ltr_M2.json" \
  --out "reports/lessons/identity_audit_$ID.json" || echo "STEP combine FAILED"
echo "fin=$(date -Is)"
