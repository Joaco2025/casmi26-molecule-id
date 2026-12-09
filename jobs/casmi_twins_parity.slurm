#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-twins-parity
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Parity of the identity-twin merge in the real inference path (gen_rank.rank_molecule_gen with twins on) with the
# merged training exports of the identity audit (runs/2250992/merged/M2_{v2h,v31}), feature by feature, on
# N_CHANGED molecules whose export rows the merge changed + N_RANDOM others per family (scripts/check_twins_parity.py).
# Env: MODEL (default the production fase3g dir; the merge mode is forced with TWINS, default M2), TWINS, N_CHANGED,
# N_RANDOM. Output: reports/lessons/twins_parity_<job>.json + .csv.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
MODEL=${MODEL:-data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone}
TWINS=${TWINS:-M2}
R="$ROOT/runs"
export OMP_NUM_THREADS=1 TMPDIR=/tmp/casmi_twins_$ID
mkdir -p "$TMPDIR"
unset CASMI_SELECT
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL twins=$TWINS"
H2=""; E2=""; H3=""; E3=""
for s in 0 1 2 3 4; do
  H2="$H2,data/artifacts/holdout_v2h_s$s"; E2="$E2,data/artifacts/enc_pred_2247113/s$s.parquet"
  H3="$H3,data/artifacts/holdout_v31_s$s"; E3="$E3,$R/2247525/enc_pred/s$s.parquet"
done
.venv/bin/python scripts/check_twins_parity.py --model "$MODEL" --twins "$TWINS" \
  --family "v2h=$R/2248731/topn,$R/2250992/merged/M2_v2h$H2$E2" "v31=$R/2248346/topn,$R/2250992/merged/M2_v31$H3$E3" \
  --n-changed "${N_CHANGED:-150}" --n-random "${N_RANDOM:-50}" --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --out "reports/lessons/twins_parity_$ID.json" && STATUS=0 || STATUS=$?
echo "fin=$(date -Is) status=$STATUS"
exit $STATUS
