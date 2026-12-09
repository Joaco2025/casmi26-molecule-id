#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-head-judge
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Isomer judge J512 (runs/2248089/judge/best) as features of the head stage on the ens4 order (job 2251392 head rows,
# out-of-fold ens4 scores runs/2251291/oof_D.parquet), paired against the current head (ice_only) in the same run.
# Judge scores of the head rows: jobs/casmi_judge_score.slurm with --rows (env J31, J2H = their score parquets;
# JCOL = the judge column in them, default J512).
#
# Design fixed BEFORE looking at seeds 3-4 (reports/lessons/judge_in_head_2026-12-01.md):
#   K = 10, rule reorder, rate 2 % (threshold = quantile 0.98 of the s0-2 out-of-fold conf of each model);
#   two feature variants: ice_judge (ice_only + judge raw / cov / ncov / z / hrank / d_judge / d_judge_z) and
#   ice_judge_rank (only the scale-free ones). Selection on s0-2: the variant with the larger v3.2 delta against
#   ice_only at reorder 2 %; only that one is read on s3-4. Candidate: s3-4 v3.2 CI95 > 0 and c1 (v2h, v31) and
#   c2 popular not hurt. Strata: molecules with / without an ICEBERG score in the head (--strata-ice).
# Writes reports/lessons/head_judge_oof_$ID.json, runs/$ID/head_rr.parquet and the head_rr_pair reports
# reports/lessons/head_pair_judge_{rank,full}_{s02,s34,all}_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${J31:?set J31 (judge scores of the v31 head rows)}" "${J2H:?set J2H (judge scores of the v2h head rows)}"
mkdir -p "/tmp/casmi_head_$ID" "$ROOT/runs/$ID"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} TMPDIR="/tmp/casmi_head_$ID"
R="$ROOT/runs"
S=$R/2251291/oof_D.parquet
ICE31="$R/2250580/iceberg/scores.parquet,$R/2250704/iceberg/scores.parquet,$R/2250706/iceberg/scores.parquet"
ICE2H="$R/2250583/iceberg/scores.parquet,$R/2250705/iceberg/scores.parquet,$R/2250707/iceberg/scores.parquet"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) j31=$J31 j2h=$J2H jcol=${JCOL:-J512}"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_stage_oof.py tests/test_head_stage.py
.venv/bin/python scripts/head_stage_oof.py oof --head "$R/2251392/head" --scores "$S" --ice v31="$ICE31" v2h="$ICE2H" \
  --judge v31="$J31" v2h="$J2H" --judge-col "${JCOL:-J512}" --strata-ice \
  --sets ice_only ice_judge ice_judge_rank --rates 0.02 \
  --pair ice_judge:ice_only ice_judge_rank:ice_only \
  --out "reports/lessons/head_judge_oof_$ID.json" --rr-out "$R/$ID/head_rr.parquet"
RR="$R/$ID/head_rr.parquet"
for V in full rank; do
  SET=ice_judge; [ "$V" = rank ] && SET=ice_judge_rank
  for SEEDS in "0 1 2:s02" "3 4:s34" ":all"; do
    SS=${SEEDS%%:*}; NAME=${SEEDS##*:}
    # shellcheck disable=SC2086
    .venv/bin/python scripts/head_rr_pair.py --a "$RR" --b "$RR" --col-a 'rr:ice_only|reorder_r0.020' \
      --col "rr:$SET|reorder_r0.020" ${SS:+--seeds $SS} --key "judge_${V}_vs_head" \
      --out "reports/lessons/head_pair_judge_${V}_${NAME}_$ID.json"
  done
done
echo "fin=$(date -Is)"
