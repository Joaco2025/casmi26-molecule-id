#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-dndec
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# De novo candidates with the inference decoder (scripts/denovo_infer.py, the code infer.py runs) for every molecule
# of holdout_${HFAM}_s0..4. HFAM=v2h|v31; TARGETS=existing targets parquet (else scripts/c3_targets.py computes them);
# GENMODEL (default runs/2247479/model = gen-S), BEAM (32), NRET (25). Encoder predictions: v2h enc_pred_2247113,
# v31 runs/2247525/enc_pred. Output: runs/$ID/denovo_${HFAM}.parquet (+ .status.json), runs/$ID/targets_${HFAM}.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
HFAM=${HFAM:?set HFAM=v2h or v31}
GENMODEL=${GENMODEL:-$ROOT/runs/2247479/model}
BEAM=${BEAM:-32}
NRET=${NRET:-25}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-8}
case "$HFAM" in
  v2h) EP=data/artifacts/enc_pred_2247113 ;;
  v31) EP=$ROOT/runs/2247525/enc_pred ;;
  *) echo "unknown HFAM=$HFAM" >&2; exit 2 ;;
esac
H=""; E=""
for s in 0 1 2 3 4; do H="$H data/artifacts/holdout_${HFAM}_s${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) hfam=$HFAM genmodel=$GENMODEL beam=$BEAM nret=$NRET"
T=${TARGETS:-$OUT/targets_${HFAM}.parquet}
if [ -z "${TARGETS:-}" ]; then
  # shellcheck disable=SC2086
  $PY scripts/c3_targets.py --holdouts $H --enc-pred $E --workers "$W" --out "$T"
fi
# shellcheck disable=SC2086
$PY scripts/denovo_infer.py --model "$GENMODEL" --requests "$T" --enc-pred $E --beam "$BEAM" --n-return "$NRET" \
  --workers "$W" --budget 20000 --out "$OUT/denovo_${HFAM}.parquet"
du -sh "$OUT"
echo "fin=$(date -Is)"
