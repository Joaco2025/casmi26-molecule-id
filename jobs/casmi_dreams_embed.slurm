#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-dreams-embed
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# DreaMS embeddings on 1 MI210 (scripts/dreams_embed.py, env of jobs/casmi_dreams_env.slurm): the query spectra of
# the holdouts in HOLDOUTS (default: v3.1 and v2h, seeds 0-4) and the library rows LIB_A..LIB_B (default: all), in
# shards of SHARD rows. Output: $OUT (default runs/dreams_emb_v1; shared so that several jobs can fill it) with
# q_<holdout>.npy (+ .ids.parquet) and lib_<a>_<b>.npy. Existing files are skipped, never overwritten.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
P="$ROOT/dreams-venv/bin/python"
OUT=${OUT:-$ROOT/runs/dreams_emb_v1}
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/external_code/DreaMS-main:$ROOT/pydeps" WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
export MPLCONFIGDIR="/tmp/$USER-$ID/mpl" NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
DEV=${DEVICE:-cuda}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) out=$OUT device=$DEV"
HOLDOUTS=${HOLDOUTS-holdout_v31_s0 holdout_v31_s1 holdout_v31_s2 holdout_v31_s3 holdout_v31_s4 holdout_v2h_s0 holdout_v2h_s1 holdout_v2h_s2 holdout_v2h_s3 holdout_v2h_s4}
for H in $HOLDOUTS; do
  [ -e "$OUT/q_$H.npy" ] && { echo "skip q_$H"; continue; }
  "$P" scripts/dreams_embed.py --queries "data/artifacts/$H/queries.parquet" --out "$OUT/q_$H.npy" --device "$DEV"
done
N=${LIB_B:-$("$P" -c "import pandas as pd; print(len(pd.read_parquet('data/artifacts/library/meta.parquet', columns=['row'])))")}
S=${SHARD:-250000}
A=${LIB_A:-0}
while [ "$A" -lt "$N" ]; do
  B=$((A + S)); [ "$B" -gt "$N" ] && B=$N
  if [ -e "$OUT/lib_${A}_${B}.npy" ]; then echo "skip lib_${A}_${B}"; else
    "$P" scripts/dreams_embed.py --library data/artifacts/library --rows "$A" "$B" --out "$OUT/lib_${A}_${B}.npy" --device "$DEV"
  fi
  A=$B
done
echo "fin=$(date -Is)"
