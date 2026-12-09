#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fiora-head
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Cut B, steps 2-5 (reports/lessons/fiora_head_2026-12-02.md): FIORA as head-stage features, out of fold, paired
# against the production head (ice_only, K = 10, reorder, 2 %) in the same run, same recipe as the J512 head
# experiment (jobs/casmi_head_judge.slurm). FIO = output dir of jobs/casmi_fiora_head_score.slurm. FIORA's entropy goes
# in the judge slot (--judge-col fio_ent); set ice_fio = ice_only + judge, d_judge, judge_hrank, judge_cov.
# BLIND: only seeds 0-2 are bootstrapped / printed (--report-seeds 0 1 2); seeds 3-4 stay sealed in
# runs/$ID/head_rr.parquet. Rule fixed beforehand: only if s0-2 v3.2 >= +0.002 with CI lo > 0 and neither c1 (v2h,
# v31) nor v2h:c2 has CI < 0, the confirmation reads seeds 3-4 once (CONFIRM_RR=that parquet: only the s3-4 pair and
# strata, nothing recomputed).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${FIO:?set FIO (runs/<score job>/fiora_head)}"
mkdir -p "/tmp/casmi_head_$ID" "$ROOT/runs/$ID"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} TMPDIR="/tmp/casmi_head_$ID"
R="$ROOT/runs"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) fio=$FIO confirm=${CONFIRM_RR:-}"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_stage_oof.py tests/test_head_stage.py tests/test_fiora_head.py
COLA='rr:ice_only|reorder_r0.020'
COLB='rr:ice_fio|reorder_r0.020'
if [ -n "${CONFIRM_RR:-}" ]; then
  .venv/bin/python scripts/head_rr_pair.py --a "$CONFIRM_RR" --b "$CONFIRM_RR" --col-a "$COLA" --col "$COLB" \
    --seeds 3 4 --key fiora_vs_head --out "reports/lessons/fiora_head_pair_s34_$ID.json"
  .venv/bin/python scripts/fiora_head.py strata --rr "$CONFIRM_RR" --col-a "$COLA" --col-b "$COLB" --fiora "$FIO" \
    --head "$R/2251392/head" --seeds 3 4 --out "reports/lessons/fiora_head_strata_s34_$ID.json"
  echo "fin=$(date -Is)"; exit 0
fi
S=$R/2251291/oof_D.parquet
ICE31="$R/2250580/iceberg/scores.parquet,$R/2250704/iceberg/scores.parquet,$R/2250706/iceberg/scores.parquet"
ICE2H="$R/2250583/iceberg/scores.parquet,$R/2250705/iceberg/scores.parquet,$R/2250707/iceberg/scores.parquet"
.venv/bin/python scripts/head_stage_oof.py oof --head "$R/2251392/head" --scores "$S" --ice v31="$ICE31" v2h="$ICE2H" \
  --judge v31="$FIO/scores_v31.parquet" v2h="$FIO/scores_v2h.parquet" --judge-col fio_ent \
  --sets ice_only ice_fio --rates 0.02 --pair ice_fio:ice_only --report-seeds 0 1 2 \
  --out "reports/lessons/fiora_head_oof_$ID.json" --rr-out "$R/$ID/head_rr.parquet"
RR="$R/$ID/head_rr.parquet"
.venv/bin/python scripts/head_rr_pair.py --a "$RR" --b "$RR" --col-a "$COLA" --col "$COLB" --seeds 0 1 2 \
  --key fiora_vs_head --out "reports/lessons/fiora_head_pair_s02_$ID.json"
.venv/bin/python scripts/fiora_head.py strata --rr "$RR" --col-a "$COLA" --col-b "$COLB" --fiora "$FIO" \
  --head "$R/2251392/head" --seeds 0 1 2 --test data/test.parquet --out "reports/lessons/fiora_head_strata_s02_$ID.json"
echo "fin=$(date -Is)"
