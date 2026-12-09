#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-mine-judge
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Hard-negative lists of the isomer judge (scripts/mine_judge_lists.py) on 1 MI210: the tiered lists of
# build_judge_data.py --hard-tani scored by a trained judge, kept = truth + Tanimoto tier + the judge's top pool decoys
# + random pool decoys. Env: DATA (required, tiered shards), JUDGE (default runs/2248089/judge/best = J512),
# EXTRA_ARGS (e.g. "--n-mine 8 --n-out 25"). Output: runs/$ID/judge_hard/{shard_00000.npz,mine.json}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${DATA:?set DATA}"
JUDGE=${JUDGE:-$ROOT/runs/2248089/judge/best}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA judge=$JUDGE extra=${EXTRA_ARGS:-none}"
# shellcheck disable=SC2086
.venv/bin/python scripts/mine_judge_lists.py --data "$DATA" --judge "$JUDGE" --out "$ROOT/runs/$ID/judge_hard" \
  --device cuda ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
