#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fiora-head-score
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Cut B, step 1 (reports/lessons/fiora_head_2026-12-02.md): FIORA OS v1.0.0 entropy similarity of the K = 10 head
# rows of the ens4 out-of-fold order (runs/2251392/head, same rows as the J512 head experiment) against the query
# spectra (scripts/fiora_head.py score; scoring = scripts/fiora_pairs.py). Every seed is scored so the out-of-fold
# head trains on homogeneous features; only seeds 0-2 are reported by the measurement job. FIORA and its deps live on
# the node-local /scratch only (Lustre file quota), same install as jobs/casmi_fiora_pairs.slurm. LIMIT=N: smoke on
# N molecules. CPU only. Output: runs/$ID/fiora_head/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
TB="$ROOT/data/external/fiora_20261202/fiora-e19ef82.tar.gz"
C="$ROOT/runs/iceberg_oof_cands_20261127"
SPEC_V31="v31=$ROOT/runs/2251282/topn/spectra.parquet,$ROOT/runs/2248346/topn/spectra.parquet,$C/v31_0_100/spectra.parquet,$C/v31_100_200/spectra.parquet"
SPEC_V2H="v2h=$ROOT/runs/2251286/topn/spectra.parquet,$ROOT/runs/2248731/topn/spectra.parquet,$C/v2h_0_100/spectra.parquet,$C/v2h_100_200/spectra.parquet"
LIMIT=${LIMIT:-0}
S="/scratch/$USER/fiora_$ID"
mkdir -p "$S"
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_CACHE_DIR="$S/pip_cache"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) limit=$LIMIT"
echo "d5259518eddce463f13d5909fd2bb36dce14c225952729a1455b54892283f72e  $TB" | sha256sum -c -
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_fiora_head.py tests/test_fiora_pairs.py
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$S/mpl" NUMBA_CACHE_DIR="$S/numba"
.venv/bin/python scripts/fiora_head.py score --head "$ROOT/runs/2251392/head" --spectra "$SPEC_V31" "$SPEC_V2H" \
  --fiora-src "$SRC" --fiora-extra "$S/site" --out "$ROOT/runs/$ID/fiora_head" \
  --workers "${SLURM_CPUS_PER_TASK:-32}" --limit "$LIMIT"
echo "fin=$(date -Is)"
