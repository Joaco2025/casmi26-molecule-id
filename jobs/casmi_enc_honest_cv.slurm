#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-enc-honest
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# What does the in-sample encoder of the v3.1 production export cost? LEAK and HONEST (required): two exports of
# jobs/casmi_export_v31_encpred.slurm (runs/<id>/topn), the first with runs/2247525/enc_pred (the encoder saw the
# c2'/c2''/c3 truths), the second with out-of-sample predictions. All out of fold, P1 config, 3 seeds bagged:
#   C  control  train + score on LEAK, paired against the production reference (code drift since runs/2248346)
#   A  reality  train on LEAK, score on HONEST (what the packaged ranker meets on unseen molecules)
#   B  fix      train + score on HONEST, paired against A
# Writes reports/lessons/enc_honest_{C,A,B}_$ID.json and runs/$ID/oof_{A,B}.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${LEAK:?set LEAK}" "${HONEST:?set HONEST}"
T=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS=$T
V2H="$ROOT/runs/2248731/topn"
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
L=reports/lessons
mkdir -p "$ROOT/runs/$ID"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) leak=$LEAK honest=$HONEST bag=${BAG:-3}"
.venv/bin/python -m pytest -q tests/test_ltr_union_cv.py
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$V2H" v31="$LEAK" --model-features "$F" --threads "$T" \
  --rounds 500 --ref "$L/prod_P1_mix_r500.json" --out "$L/enc_honest_C_$ID.json"
.venv/bin/python scripts/ltr_union_cv.py --train-topn v2h="$V2H" v31="$LEAK" --topn v2h="$V2H" v31="$HONEST" \
  --model-features "$F" --threads "$T" --rounds 500 --bag "${BAG:-3}" --out "$L/enc_honest_A_$ID.json" \
  --dump-scores "$ROOT/runs/$ID/oof_A.parquet" --dump-cols enc_cos,enc_tani
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$V2H" v31="$HONEST" --model-features "$F" --threads "$T" \
  --rounds 500 --bag "${BAG:-3}" --ref "$L/enc_honest_A_$ID.json" --out "$L/enc_honest_B_$ID.json" \
  --dump-scores "$ROOT/runs/$ID/oof_B.parquet" --dump-cols enc_cos,enc_tani
.venv/bin/python scripts/single_feature_mrr.py --oof "$ROOT/runs/$ID/oof_B.parquet" --scores cv enc_cos enc_tani \
  --out "$L/single_feature_mrr_enc_honest_$ID.json"
echo "fin=$(date -Is)"
