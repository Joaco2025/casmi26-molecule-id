#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-massleak
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Provenance leak of mass_err_ppm (scripts/mass_leak_audit.py, reports/lessons/mass_leak_2026-11-30.md): (1) tests,
# (2) sanitised copies of the production exports (v2h, v3.1, np2 panel) under runs/$ID/clean_*, (3) leak detectors
# per class + provenance + generic float-precision test, (4) mass_err_ppm importance / thresholds of the production
# final and first-stage models, (5) production OOF reproduced with permutation / sanitised scoring / clean retrain
# (same folds, 500 rounds) and the np2 panel, (6) mass errors on the visible test, (7) one combined JSON.
# Writes only under runs/$ID/ and reports/lessons/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
PY=.venv/bin/python
S=scripts/mass_leak_audit.py
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
$PY -m pytest -q -p no:cacheprovider tests/test_mass_leak_audit.py

V2H="$ROOT/runs/2248731/topn"
V31="$ROOT/runs/2248346/topn"
NP2="$ROOT/runs/2248348/topn"
PROD=data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone
FEATS=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
for P in v2h:$V2H v31:$V31 np2:$NP2; do
  $PY $S sanitize --topn "${P#*:}" --out "$OUT/clean_${P%%:*}"
done

$PY $S characterise --topn v2h="$V2H" v31="$V31" np2="$NP2" --candidates data/artifacts/candidates.parquet \
  --model-features $FEATS --out "$OUT/char.json" || echo "STEP characterise FAILED"

$PY $S importance --models final=$PROD topn=$PROD/topn_ranker --topn v2h="$V2H" v31="$V31" \
  --out "$OUT/imp.json" || echo "STEP importance FAILED"

$PY $S visible --labels "$ROOT/runs/diagnose_test_vs_harness/visible_test_labels.parquet" \
  --importance "$OUT/imp.json" --out "$OUT/vis.json" || echo "STEP visible FAILED"

$PY $S oof --topn v2h="$V2H" v31="$V31" --clean-topn v2h="$OUT/clean_v2h" v31="$OUT/clean_v31" \
  --np2 "$NP2" --np2-clean "$OUT/clean_np2" --model-features $FEATS --rounds 500 --threads 32 \
  --oof-ref "$ROOT/runs/2250563/oof.parquet" --dump-scores "$OUT/oof_scores.parquet" --out "$OUT/oof.json" \
  || echo "STEP oof FAILED"

$PY $S combine --job "$ID" --parts characterise="$OUT/char.json" importance="$OUT/imp.json" \
  visible="$OUT/vis.json" oof="$OUT/oof.json" --out "reports/lessons/mass_leak_$ID.json" || echo "STEP combine FAILED"
echo "fin=$(date -Is)"
