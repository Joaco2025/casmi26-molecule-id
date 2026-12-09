#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-head-ens4
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Does the head stage (ICEBERG-only second model on the first 10 identities) add on top of the ens4 ranker? Same two
# steps as the head candidate (jobs/casmi_head_rerank.slurm MODE=build, then scripts/head_stage_oof.py oof), with the
# out-of-fold order of the ens4 ranker (oof_D of job 2251291) and the ens4 exports. The ICEBERG / GLACIER score files
# are the ones computed for the production order: rows of the ens4 head that production never ranked high have no
# score (the log of the build prints the coverage). Writes runs/$ID/head and reports/lessons/head_ens4_oof_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
mkdir -p "/tmp/casmi_head_$ID"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} TMPDIR="/tmp/casmi_head_$ID"
R="$ROOT/runs"
S=${SCORES:-$R/2251291/oof_D.parquet}
TAG=${TAG:-ens4}   # name of the report: head_${TAG}_oof_$ID.json (e.g. TAG=prodhonest with SCORES=oof_P and its exports)
V31=${V31:-$R/2251282/topn}
V2H=${V2H:-$R/2251286/topn}
ICE31="$R/2250580/iceberg/scores.parquet,$R/2250704/iceberg/scores.parquet,$R/2250706/iceberg/scores.parquet"
ICE2H="$R/2250583/iceberg/scores.parquet,$R/2250705/iceberg/scores.parquet,$R/2250707/iceberg/scores.parquet"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) scores=$S"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_rerank.py
.venv/bin/python scripts/head_rerank.py build --scores "$S" --topn v31="$V31" v2h="$V2H" \
  --ice v31="$ICE31" v2h="$ICE2H" \
  --gla v31="$R/2250731/glacier/scores.parquet,$R/2250733/glacier/scores.parquet" \
        v2h="$R/2250732/glacier/scores.parquet,$R/2250734/glacier/scores.parquet" \
  --out "$R/$ID/head"
.venv/bin/python scripts/head_stage_oof.py oof --head "$R/$ID/head" --scores "$S" --ice v31="$ICE31" v2h="$ICE2H" \
  --sets ice_only --out "reports/lessons/head_${TAG}_oof_$ID.json" --rr-out "$R/$ID/head_rr.parquet"
echo "fin=$(date -Is)"
