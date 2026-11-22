#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-dnv31
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# De novo candidates for harness v3.1: (1) target formulas of the generated path (scripts/c3_targets.py), (2) the de
# novo decoder on them (scripts/generate_candidates.py gen --formula c3eval, beam 32, n_return 100, 1 thread/worker).
# GENMODEL=dir of the decoder (default runs/2247479/model = gen-S), EP=dir with v3.1 encoder predictions s*.parquet
# (default runs/2247525/enc_pred). Output: runs/$ID/targets_v31.parquet, runs/$ID/gen_eval/{mols,cands}.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
GENMODEL=${GENMODEL:-$ROOT/runs/2247479/model}
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-8}
H=""; E=""
for s in 0 1 2 3 4; do H="$H data/artifacts/holdout_v31_s${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) genmodel=$GENMODEL"
# shellcheck disable=SC2086
$PY scripts/c3_targets.py --holdouts $H --enc-pred $E --workers "$W" --out "$OUT/targets_v31.parquet"
# shellcheck disable=SC2086
$PY scripts/generate_candidates.py gen --model "$GENMODEL" --holdouts $H --enc-pred $E --classes 1,3,5,6 \
  --formula c3eval --c3-eval "$OUT/targets_v31.parquet" --workers "$W" --threads 1 --out "$OUT/gen_eval"
du -sh "$OUT"
echo "fin=$(date -Is)"
