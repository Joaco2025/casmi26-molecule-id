#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-head-rerank
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Second-stage re-ranker of the head of the production list (scripts/head_rerank.py).
#   MODE=build: head rows of the production OOF order with every side signal -> runs/<job>/head (new directory)
#   MODE=eval HEAD=runs/<build job>/head: description + out-of-fold second stage -> reports/lessons/head_rerank_<job>.json
# EXTRA_ARGS is appended to the script call (e.g. "--ks 5" or "--n-boot 200").
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
MODE=${MODE:?set MODE=build or MODE=eval}
mkdir -p "/tmp/casmi_head_$ID"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} TMPDIR="/tmp/casmi_head_$ID"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) mode=$MODE"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_rerank.py
R="$ROOT/runs"
case "$MODE" in
  build)
    # shellcheck disable=SC2086
    .venv/bin/python scripts/head_rerank.py build --scores "$R/2250563/oof.parquet" \
      --topn v31="$R/2248346/topn" v2h="$R/2248731/topn" \
      --ice v31="$R/2250580/iceberg/scores.parquet,$R/2250704/iceberg/scores.parquet,$R/2250706/iceberg/scores.parquet" \
            v2h="$R/2250583/iceberg/scores.parquet,$R/2250705/iceberg/scores.parquet,$R/2250707/iceberg/scores.parquet" \
      --gla v31="$R/2250731/glacier/scores.parquet,$R/2250733/glacier/scores.parquet" \
            v2h="$R/2250732/glacier/scores.parquet,$R/2250734/glacier/scores.parquet" \
      --out "$R/$ID/head" ${EXTRA_ARGS:-}
    ;;
  eval)
    : "${HEAD:?set HEAD=runs/<build job>/head}"
    # shellcheck disable=SC2086
    .venv/bin/python scripts/head_rerank.py eval --head "$HEAD" --out "reports/lessons/head_rerank_$ID.json" ${EXTRA_ARGS:-}
    ;;
  *) echo "MODE must be build or eval" >&2; exit 1 ;;
esac
echo "fin=$(date -Is)"
