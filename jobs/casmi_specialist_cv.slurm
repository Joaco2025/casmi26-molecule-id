#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-spec-cv
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# "Specialist rankers as a second engine": the P1 ranker retrained out of fold with a family of features removed or on
# one family of classes, on the honest ens4 exports (v2h 2251286, v3.1 2251282), then fused by identity with the full
# ranker (engine 1 = E1, default the oof_D dump of job 2251291) by scripts/rrf_two_engines.py: reciprocal-rank fusion
# and "leader of engine 2 at rank 2" with rank 1 locked. Same seed as engine 1, so the folds are the same.
# Writes runs/$ID/oof_<name>.parquet, reports/lessons/spec_<name>_$ID.json and reports/lessons/spec_fuse_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
T=${SLURM_CPUS_PER_TASK:-32}
B=${BAG:-3}
export OMP_NUM_THREADS=$T
V2H=${V2H:-$ROOT/runs/2251286/topn}
V31=${V31:-$ROOT/runs/2251282/topn}
E1=${E1:-$ROOT/runs/2251291/oof_D.parquet}
REF=${REF:-reports/lessons/enc_swap_D_2251291.json}
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
L=reports/lessons
O="$ROOT/runs/$ID"
mkdir -p "$O"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) v2h=$V2H v31=$V31 e1=$E1 bag=$B"
.venv/bin/python -m pytest -q tests/test_ltr_union_cv.py tests/test_rrf_two_engines.py
POP="pop,log_nsid,log_npmid,pop_rel,rule_score,rule_rank"
LIB="lib_cos,lib_matched,lib_cos_rel,analog_score,analog_rel,nb_n,nb_mcos_max,nb_mcos_mean,nb_tani_max,nb_tani_top1,nb_tani_max_rel,rule_score,rule_rank"
S2=""
run() {   # name, extra arguments of ltr_union_cv.py
  local name=$1
  shift
  echo "== $name"
  .venv/bin/python scripts/ltr_union_cv.py --topn v2h="$V2H" v31="$V31" --model-features "$F" --threads "$T" \
    --rounds 500 --bag "$B" --ref "$REF" --out "$L/spec_${name}_$ID.json" --dump-scores "$O/oof_$name.parquet" "$@"
  S2="$S2 $name=$O/oof_$name.parquet"
}
run nopop --drop "$POP"
run nolib --drop "$LIB"
run spectral --drop "$POP,$LIB,in_coconut"
run v31only --train-classes "v31:c1,v31:c2p,v31:c2q,v31:c3"
run v2honly --train-classes "v2h:c1,v2h:c2,v2h:c2b,v2h:c3"
echo "== fusion"
# shellcheck disable=SC2086
.venv/bin/python scripts/rrf_two_engines.py --scores "$E1" --topn v31="$V31" v2h="$V2H" --engines --scores2 $S2 \
  --w2 0.3 0.6 1.0 --out "$L/spec_fuse_$ID.json"
echo "fin=$(date -Is)"
