#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-enc-swap
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Honest reading of the production ranker and of two fixes for its in-sample encoder features on v3.1. Exports of
# jobs/casmi_export_v31_encpred.slurm (runs/<id>/topn), all required:
#   LEAK   v3.1, runs/2247525/enc_pred (production encoder, which saw the c2'/c2''/c3 truths)
#   TWIN   v3.1, the production encoder recipe retrained with encoder_excl_v31.json (out of sample)
#   ENS31  v3.1, ensemble s1..s4 (enc_pred_2248046/v31)      ENSV2H  v2h, the same ensemble (enc_pred_2248046/v2h)
# Out of fold, P1 config, BAG seeds (default 3):
#   P   production as it meets unseen molecules: train on v2h(prod) + LEAK, score v2h(prod) + TWIN
#   D1  same encoder, ranker retrained on honest features: train + score v2h(prod) + TWIN, paired against P
#   D   ensemble encoder: train + score ENSV2H + ENS31, paired against P
# Writes reports/lessons/enc_swap_{P,D1,D}_$ID.json and runs/$ID/oof_{P,D1,D}.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${LEAK:?set LEAK}" "${TWIN:?set TWIN}" "${ENS31:?set ENS31}" "${ENSV2H:?set ENSV2H}"
T=${SLURM_CPUS_PER_TASK:-32}
B=${BAG:-3}
export OMP_NUM_THREADS=$T
V2H="$ROOT/runs/2248731/topn"
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
L=reports/lessons
O="$ROOT/runs/$ID"
mkdir -p "$O"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) leak=$LEAK twin=$TWIN ens31=$ENS31 ensv2h=$ENSV2H bag=$B"
.venv/bin/python -m pytest -q tests/test_ltr_union_cv.py
echo "== P"
.venv/bin/python scripts/ltr_union_cv.py --train-topn v2h="$V2H" v31="$LEAK" --topn v2h="$V2H" v31="$TWIN" \
  --model-features "$F" --threads "$T" --rounds 500 --bag "$B" --out "$L/enc_swap_P_$ID.json" \
  --dump-scores "$O/oof_P.parquet" --dump-cols enc_cos,enc_tani
echo "== D1"
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$V2H" v31="$TWIN" --model-features "$F" --threads "$T" \
  --rounds 500 --bag "$B" --ref "$L/enc_swap_P_$ID.json" --out "$L/enc_swap_D1_$ID.json" \
  --dump-scores "$O/oof_D1.parquet" --dump-cols enc_cos,enc_tani
echo "== D"
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$ENSV2H" v31="$ENS31" --model-features "$F" --threads "$T" \
  --rounds 500 --bag "$B" --ref "$L/enc_swap_P_$ID.json" --out "$L/enc_swap_D_$ID.json" \
  --dump-scores "$O/oof_D.parquet" --dump-cols enc_cos,enc_tani
echo "fin=$(date -Is)"
