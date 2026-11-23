#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-gentime
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Kaggle-like timing on 4 CPUs / 30 GB of infer.py --ranker ltr with an ltr_gen model (cascade ltr_gen -> ltr_enc ->
# ltr -> rule): visible test (400 molecules) and holdout_v3_s0 (645 molecules, 1-10 spectra each). LTRGEN=dir.
# Prints seconds, ranker rung and fallback warnings; projects seconds for 1,200 molecules.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${LTRGEN:?set LTRGEN}"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) ltr_gen=$LTRGEN"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
DNARGS=()   # LTRGENDN=dir GENERATOR=dir: also the GD de novo stages
if [ -n "${LTRGENDN:-}" ]; then DNARGS=(--ltr-gen-dn "$LTRGENDN" --generator "${GENERATOR:?set GENERATOR}"); fi
run() {  # name, queries, extra...
  local name=$1 q=$2; shift 2
  $PY kaggle/inference/infer.py --local --ranker ltr --workers 4 --analogs data/artifacts/analogs_kaggle \
    --ltr-gen "$LTRGEN" "${DNARGS[@]}" --queries "$q" --out "$OUT/submission_$name.csv" "$@" 2>&1 | tee "$OUT/timing_$name.txt"
  local n s
  n=$($PY -c "import pandas as pd,sys; print(pd.read_parquet(sys.argv[1])['molecule_id'].nunique())" "$q")
  s=$(grep -o 'seconds=[0-9]*' "$OUT/timing_$name.txt" | tail -1 | cut -d= -f2)
  echo "PROJECTION $name: $n molecules in ${s}s -> $(( s * 1200 / n ))s for 1200 molecules"
}
echo "== visible test =="
run test data/test.parquet --sample data/sample_submission.csv ${RUNARGS:-}
echo "== holdout_v3_s0 =="
run v3s0 data/artifacts/holdout_v3_s0/queries.parquet ${RUNARGS:-}
grep -h "^ranker=\|^generation:\|^de novo\|WARNING\|submission valid\|seconds=\|PROJECTION" "$OUT"/timing_*.txt
echo "fin=$(date -Is)"
