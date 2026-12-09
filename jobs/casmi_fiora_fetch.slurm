#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fiora-fetch
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# FIORA OS v1.0.0 (BAMeScience/fiora, MIT; weights trained on MSnLib v7, CC BY 4.0, no NIST; host thread 751373):
# 1) download the repo tarball at a fixed commit into a NEW dir data/external/fiora_20261202/ (one file, sha256);
# 2) on the node-local /scratch (Lustre file quota at 98.7 %): extract, pip install --no-deps --target the pure-python
#    deps FIORA needs on top of .venv (numpy/pandas/rdkit) + pydeps (torch 2.8 CPU), import check;
# 3) dump FIORA's python sources into ONE text file in runs/$ID (to read the API) and run the README example.
# TLS verified with the system bundle. Writes at most ~6 files on Lustre.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
SHA=${FIORA_SHA:-e19ef82c9a6cb9dbac92bce23e914008f1aeb44e}
DEST="$ROOT/data/external/fiora_20261202"
TB="$DEST/fiora-${SHA:0:7}.tar.gz"
R="$ROOT/runs/$ID"
S="/scratch/$USER/fiora_$ID"
mkdir -p "$R" "$S"
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_CACHE_DIR="$S/pip_cache"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) fiora_sha=$SHA"

if [ ! -s "$TB" ]; then
  mkdir -p "$DEST"
  curl -fsSL --cacert "$PIP_CERT" --retry 3 --retry-delay 10 --max-time 900 -o "$S/dl.tar.gz" \
    "https://codeload.github.com/BAMeScience/fiora/tar.gz/$SHA"
  cp -n "$S/dl.tar.gz" "$TB"
  echo "downloaded $(date -u +%Y-%m-%dT%H:%MZ) $(stat -c %s "$TB") bytes"
fi
sha256sum "$TB"
ls -la "$TB"

tar -xzf "$TB" -C "$S"
SRC=$(ls -d "$S"/fiora-*/ | head -1)
echo "src=$SRC"
ls -la "$SRC" "$SRC/fiora/resources/models"
sha256sum "$SRC"/fiora/resources/models/fiora_OS_v1.0.0* "$SRC/LICENSE"
head -5 "$SRC/LICENSE"

"$ROOT/code/.venv/bin/python" -m venv "$S/pipenv"
"$S/pipenv/bin/python" -m pip --version
"$S/pipenv/bin/python" -m pip install -q --no-deps --target "$S/site" \
  torch_geometric==2.6.1 lightning-fabric==2.6.1 lightning-utilities==0.15.2 torchmetrics==1.8.1 dill==0.3.9 \
  treelib==1.7.1 spectrum_utils==0.4.2 pyteomics==4.7.5 fastobo==0.13.0 lark==1.2.2 regex psutil pyparsing tqdm \
  requests urllib3 idna charset-normalizer certifi aiohttp aiosignal frozenlist multidict yarl propcache attrs \
  aiohappyeyeballs scikit-learn joblib threadpoolctl seaborn matplotlib contourpy cycler fonttools kiwisolver \
  ipython decorator jedi parso matplotlib-inline pexpect ptyprocess prompt_toolkit wcwidth stack_data asttokens \
  executing pure_eval traitlets six python-dateutil platformdirs appdirs
ls "$S/site" | grep dist-info | tr '\n' ' '; echo

( cd "$SRC"; for f in $(find fiora -name '*.py' | sort) scripts/fiora-predict examples/example_input.csv pyproject.toml; do
    echo "######## $f"; cat "$f"; done ) > "$R/fiora_src.txt"
wc -c "$R/fiora_src.txt"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_fiora_pairs.py || echo "tests FAILED (exit $?)"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MPLCONFIGDIR="$S/mpl" NUMBA_CACHE_DIR="$S/numba"
export FIORA_EXTRA="$S/site" FIORA_SRC="$SRC"
.venv/bin/python -I scripts/fiora_smoke.py "$SRC/examples/example_input.csv" "$R/example_spec.mgf" || echo "FAILED: smoke"
du -sh "$S"
echo "fin=$(date -Is)"
