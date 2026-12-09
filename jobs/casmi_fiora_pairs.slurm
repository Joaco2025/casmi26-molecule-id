#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fiora-pairs
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Cut A with FIORA OS v1.0.0 (reports/lessons/fiora_pairs_2026-12-02.md): truth-vs-leader pairs of
# runs/judge_pairs_s02_2251664b (v31:c2p + v2h:c2, s0-2), FIORA spectra scored against the query spectra
# (scripts/fiora_pairs.py predict), then the measurement (measure). FIORA and its pure-python deps live on the
# node-local /scratch only (Lustre file quota): the repo tarball of job 2251814 is extracted there and the deps are
# pip-installed --no-deps --target there (same list as jobs/casmi_fiora_fetch.slurm). LIMIT=N: smoke on N pairs, no
# measurement. CPU only.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
TB="$ROOT/data/external/fiora_20261202/fiora-e19ef82.tar.gz"
PAIRS="$ROOT/runs/judge_pairs_s02_2251664b/pairs.parquet"
C="$ROOT/runs/iceberg_oof_cands_20261127"
SPEC_V31="v31=$ROOT/runs/2248346/topn/spectra.parquet,$C/v31_0_100/spectra.parquet,$C/v31_100_200/spectra.parquet"
SPEC_V2H="v2h=$ROOT/runs/2248731/topn/spectra.parquet,$C/v2h_0_100/spectra.parquet,$C/v2h_100_200/spectra.parquet"
LIMIT=${LIMIT:-0}
R="$ROOT/runs/$ID"
S="/scratch/$USER/fiora_$ID"
mkdir -p "$S"
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_CACHE_DIR="$S/pip_cache"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) limit=$LIMIT"
echo "d5259518eddce463f13d5909fd2bb36dce14c225952729a1455b54892283f72e  $TB" | sha256sum -c -
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_fiora_pairs.py
if [ -n "${SCORES:-}" ]; then   # measurement only (MEASURE_OUT and/or SOURCE_OUT), on the scores of an earlier run
  [ -n "${MEASURE_OUT:-}" ] && .venv/bin/python scripts/fiora_pairs.py measure --pairs "$PAIRS" --scores "$SCORES" \
    --out "$MEASURE_OUT"
  [ -n "${SOURCE_OUT:-}" ] && .venv/bin/python scripts/fiora_pairs.py source --pairs "$PAIRS" --scores "$SCORES" \
    --library data/artifacts/library --lib pluskal_ms2 --out "$SOURCE_OUT"
  echo "fin=$(date -Is)"; exit 0
fi

tar -xzf "$TB" -C "$S"
SRC=$(ls -d "$S"/fiora-*/ | head -1)
"$ROOT/code/.venv/bin/python" -m venv "$S/pipenv"
"$S/pipenv/bin/python" -m pip install -q --no-deps --target "$S/site" \
  torch_geometric==2.6.1 lightning-fabric==2.6.1 lightning-utilities==0.15.2 torchmetrics==1.8.1 dill==0.3.9 \
  treelib==1.7.1 spectrum_utils==0.4.2 pyteomics==4.7.5 fastobo==0.13.0 lark==1.2.2 regex psutil pyparsing tqdm \
  requests urllib3 idna charset-normalizer certifi aiohttp aiosignal frozenlist multidict yarl propcache attrs \
  aiohappyeyeballs scikit-learn joblib threadpoolctl seaborn matplotlib contourpy cycler fonttools kiwisolver \
  ipython decorator jedi parso matplotlib-inline pexpect ptyprocess prompt_toolkit wcwidth stack_data asttokens \
  executing pure_eval traitlets six python-dateutil platformdirs appdirs
ls "$S/site" | grep dist-info | tr '\n' ' '; echo

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$S/mpl" NUMBA_CACHE_DIR="$S/numba"
.venv/bin/python scripts/fiora_pairs.py predict --pairs "$PAIRS" --spectra "$SPEC_V31" "$SPEC_V2H" \
  --fiora-src "$SRC" --fiora-extra "$S/site" --out "$R/fiora" --workers "${SLURM_CPUS_PER_TASK:-32}" --limit "$LIMIT"
if [ "$LIMIT" = 0 ]; then
  .venv/bin/python scripts/fiora_pairs.py measure --pairs "$PAIRS" --scores "$R/fiora/scores.parquet" \
    --out reports/lessons/fiora_pairs_s02.json
fi
echo "fin=$(date -Is)"
