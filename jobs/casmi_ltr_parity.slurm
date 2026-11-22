#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltr-parity
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Final review I1: end-to-end parity of the inference path (run_validation --ltr [--enc-pred] -> rank_molecule ->
# ltr_order) with the dataset path (train_ltr rerank over the dataset rows) for the final models, on the honest
# holdouts holdout_v2h_s0..4 (analogs_val, pop=1,coconut=0,lib=2,analog=100, tau 0.8). IN-SAMPLE numbers (the final
# models saw every identity): only the per-molecule agreement matters. Then the train-only proxy diagnostic.
# Outputs: reports/validation_<date>_parity-{noenc,enc}_job$ID[_rr].json, reports/ltr_parity_{noenc,enc}_job$ID.json,
# reports/proxy_train_only_job$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
W=pop=1,coconut=0,lib=2,analog=100
ENC_PRED=data/artifacts/enc_pred_2247113
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
HON=""
for s in 0 1 2 3 4; do
  H=data/artifacts/holdout_v2h_s${s}
  [ -s "$H/exclusions.json" ] || { echo "missing $H" >&2; exit 1; }
  HON="$HON $H"
done

.venv/bin/python scripts/proxy_train_only.py --data data/artifacts/ltr_data_2247098 \
  --rr reports/ltr_oof_M2rr_job2247143_rr.json --k 500 --tag "job${ID}" | tee "$OUT/proxy.txt"

STATUS=0
for M in noenc enc; do
  EXTRA=""; DATA=data/artifacts/ltr_data_2247098
  if [ "$M" = enc ]; then
    EXTRA="--enc-pred $ENC_PRED/s0.parquet $ENC_PRED/s1.parquet $ENC_PRED/s2.parquet $ENC_PRED/s3.parquet $ENC_PRED/s4.parquet"
    DATA=data/artifacts/ltr_data_enc_2247113
  fi
  # shellcheck disable=SC2086
  .venv/bin/python scripts/run_validation.py --workers "${SLURM_CPUS_PER_TASK:-16}" \
    --candidates data/artifacts/candidates.parquet --holdouts $HON --analogs data/artifacts/analogs_val \
    --weights "$W" --tau 0.8 --ltr "data/artifacts/ltr_$M" $EXTRA --tag "parity-${M}_job${ID}" | tee "$OUT/validation_$M.txt"
  RR=$(ls reports/validation_*_"parity-${M}_job${ID}"_rr.json)
  # shellcheck disable=SC2086
  .venv/bin/python scripts/check_ltr_parity.py --model "data/artifacts/ltr_$M" --data "$DATA" --rr "$RR" \
    --holdouts $HON --threads "${SLURM_CPUS_PER_TASK:-8}" --tag "${M}_job${ID}" | tee "$OUT/parity_$M.txt" || STATUS=1
done
echo "fin=$(date -Is) status=$STATUS"
exit $STATUS
