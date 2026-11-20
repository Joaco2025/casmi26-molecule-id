#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-phase15
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase-1.5 pipeline on CPU: analog indexes (validation without np-examples, Kaggle with everything), five v2
# holdouts, pool diagnostics (E1-E4), multi-holdout validation of the weight grid with paired bootstrap, and an
# inference timing check with the analog index. Shared artifacts in $ROOT/data/artifacts are built once (skipped when
# present, written under $SCR and moved into place); per-run reports go to the new directory $ROOT/runs/$SLURM_JOB_ID.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT" data/artifacts
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
echo "commit=$(git rev-parse --short HEAD)" | tee "$OUT/commit.txt"

PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-8}
SCR="/scratch/$USER/${SLURM_JOB_ID:?}"      # node-local, purged after 7 days; only partial files
mkdir -p "$SCR"
step() { echo "[$(date -Is)] $*"; }

# POOL=full (default) or reduced (COCONUT + train only), as in casmi_phase1.slurm. Phase 1 artifacts must exist.
POOL=${POOL:-full}
if [ "$POOL" = full ]; then POOL_FILE=data/artifacts/candidates.parquet; else POOL_FILE=data/artifacts/candidates_reduced.parquet; fi
for f in data/artifacts/library/meta.parquet "$POOL_FILE" data/test.parquet data/sample_submission.csv data/train.parquet; do
  [ -s "$f" ] || { echo "missing $f: run jobs/casmi_phase1.slurm first" >&2; exit 1; }
done

if [ ! -s data/artifacts/analogs_val/keys.parquet ]; then
  step "analog index (validation: without enveda-np-examples)"
  $PY scripts/build_analogs.py --workers "$W" --out "$SCR/analogs_val"
  mv -- "$SCR/analogs_val" data/artifacts/analogs_val
fi
if [ ! -s data/artifacts/analogs_kaggle/keys.parquet ]; then
  step "analog index (kaggle: all rows)"
  $PY scripts/build_analogs.py --workers "$W" --keep-np-examples --out "$SCR/analogs_kaggle"
  mv -- "$SCR/analogs_kaggle" data/artifacts/analogs_kaggle
fi

HOLDOUTS=""
for s in 0 1 2 3 4; do
  H=data/artifacts/holdout_v2_s$s
  if [ "$POOL" != full ]; then H=${H}_reduced; fi
  if [ ! -s "$H/exclusions.json" ]; then
    step "holdout v2 seed $s"
    $PY scripts/build_holdout.py --workers "$W" --candidates "$POOL_FILE" --n-c2b 200 \
      --c3-neighbour-tanimoto 0.7 --fps data/artifacts/analogs_val --seed "$s" --out "$SCR/holdout_s$s"
    mv -- "$SCR/holdout_s$s" "$H"
  fi
  HOLDOUTS="$HOLDOUTS $H"
  [ "$s" = 0 ] && H0=$H
done

step "diagnose pool (E1-E4) on $H0"
$PY scripts/diagnose_pool.py --workers "$W" --holdout "$H0" --candidates "$POOL_FILE" \
  --analogs data/artifacts/analogs_val --tag "${POOL}_job${SLURM_JOB_ID}" | tee "$OUT/diagnose.txt"

# The FIRST weights entry is the paired-bootstrap baseline: the honest config (no coconut prior, no analogs).
step "validation grid over 5 holdouts"
$PY scripts/run_validation.py --workers "$W" --candidates "$POOL_FILE" --holdouts $HOLDOUTS \
  --analogs data/artifacts/analogs_val --tag "${POOL}_job${SLURM_JOB_ID}" --weights \
  pop=1,coconut=0,lib=2,analog=0 pop=1,coconut=1,lib=2,analog=0 \
  pop=1,coconut=0,lib=2,analog=1 pop=1,coconut=0,lib=2,analog=3 pop=1,coconut=0,lib=2,analog=10 \
  | tee "$OUT/validation.txt"
cp -- reports/validation_*_"${POOL}_job${SLURM_JOB_ID}".json reports/diagnose_*_"${POOL}_job${SLURM_JOB_ID}".json "$OUT/"

step "inference timing, visible test with analog index, 4 workers as on Kaggle"
$PY kaggle/inference/infer.py --local --queries data/test.parquet --sample data/sample_submission.csv \
  --workers 4 --candidates "$POOL_FILE" --analogs data/artifacts/analogs_kaggle --weights pop=1,coconut=0,lib=2,analog=3 \
  --out "$OUT/visible_submission.csv" | tee "$OUT/timing_visible.txt"

echo "fin=$(date -Is)"
