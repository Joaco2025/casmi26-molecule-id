#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-head-lcurve
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Learning curve of the head stage on the ens4 order (job 2251392 head rows, out-of-fold ens4 scores
# runs/2251291/oof_D.parquet): is it data-limited? In every fold the head (ice_only, K = 10, reorder, rate 2 %,
# threshold = quantile 0.98 of its own s0-2 out-of-fold conf) is trained on a fraction f of the truth IDENTITIES of
# the training folds (0.25 / 0.5 / 0.75, subsample seeds 1 2 3; 1.0 = the current head) and scores the whole held-out
# fold. f = 1.0 must reproduce exactly the ice_only column of job 2251641 (checked below with head_rr_pair: 0 delta).
# Reading fixed beforehand (reports/lessons/head_learning_curve_2026-12-01.md): f = 0.5 loses >= 0.002 against
# f = 1.0 (all harness seeds) -> data-limited, worth enlarging; < 0.001 -> nothing to gain, closed.
# Writes reports/lessons/head_lcurve_oof_$ID.json, runs/$ID/head_rr.parquet and
# reports/lessons/head_pair_lcurve_f{050,075}_{s02,s34,all}_$ID.json (seed-mean fraction minus the full head).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
mkdir -p "/tmp/casmi_head_$ID" "$ROOT/runs/$ID"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} TMPDIR="/tmp/casmi_head_$ID"
R="$ROOT/runs"
S=$R/2251291/oof_D.parquet
ICE31="$R/2250580/iceberg/scores.parquet,$R/2250704/iceberg/scores.parquet,$R/2250706/iceberg/scores.parquet"
ICE2H="$R/2250583/iceberg/scores.parquet,$R/2250705/iceberg/scores.parquet,$R/2250707/iceberg/scores.parquet"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_stage_oof.py tests/test_head_stage.py
.venv/bin/python scripts/head_stage_oof.py oof --head "$R/2251392/head" --scores "$S" --ice v31="$ICE31" v2h="$ICE2H" \
  --sets ice_only --rates 0.02 --train-frac 0.25 0.5 0.75 1.0 --frac-seed 1 2 3 \
  --pair ice_only@f0.25s1:ice_only ice_only@f0.25s2:ice_only ice_only@f0.25s3:ice_only \
         ice_only@f0.50s1:ice_only ice_only@f0.50s2:ice_only ice_only@f0.50s3:ice_only \
         ice_only@f0.75s1:ice_only ice_only@f0.75s2:ice_only ice_only@f0.75s3:ice_only \
  --out "reports/lessons/head_lcurve_oof_$ID.json" --rr-out "$R/$ID/head_rr.parquet"
RR="$R/$ID/head_rr.parquet"
COL='rr:ice_only|reorder_r0.020'
# f = 1.0 against the current head (job 2251641, same rows / folds / threshold rule): must be exactly 0
.venv/bin/python - "$R/2251641/head_rr.parquet" "$RR" "$COL" <<'PYEOF'
import sys
import numpy as np
import pandas as pd
k = ['variant', 'seed', 'molecule_id']
a, b = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
m = a[k + [sys.argv[3]]].merge(b[k + [sys.argv[3]]], on=k, how='inner', validate='one_to_one')
same = np.array_equal(m[sys.argv[3] + '_x'].to_numpy(), m[sys.argv[3] + '_y'].to_numpy())
print(f'f=1.0 reproduces 2251641: rows a {len(a)} b {len(b)} joined {len(m)} identical {same}', flush=True)
sys.exit(0 if same and len(m) == len(a) == len(b) else 3)
PYEOF
for F in 0.50 0.75; do
  for SEEDS in "0 1 2:s02" "3 4:s34" ":all"; do
    SS=${SEEDS%%:*}; NAME=${SEEDS##*:}
    # shellcheck disable=SC2086
    .venv/bin/python scripts/head_rr_pair.py --a "$RR" --b "$RR" --col-a "$COL" \
      --col "rr:ice_only@f${F}mean|reorder_r0.020" ${SS:+--seeds $SS} --key "f${F}_vs_full" \
      --out "reports/lessons/head_pair_lcurve_f${F/./}_${NAME}_$ID.json"
  done
done
echo "fin=$(date -Is)"
