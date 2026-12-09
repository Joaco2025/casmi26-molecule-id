#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-dreams-env
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Separate environment for DreaMS (pluskal-lab, MIT; code and weights already in data/external/dreams, SOURCES.md,
# approved 2026-11-23): $ROOT/dreams-venv (created only if absent), so .venv and pydeps are not touched.
# torch is NOT installed here: the ROCm torch 2.8 of $ROOT/pydeps is put on PYTHONPATH (works on the MI210s and on CPU).
# TLS is verified with the system bundle. Ends with an import check and a 256-spectrum smoke embedding on CPU.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
V="$ROOT/dreams-venv"
D="$ROOT/external_code/DreaMS-main"
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export PIP_CACHE_DIR="$ROOT/runs/${SLURM_JOB_ID:?}/pip_cache"
mkdir -p "$PIP_CACHE_DIR"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
if [ ! -x "$V/bin/python" ]; then "$ROOT/code/.venv/bin/python" -m venv "$V"; fi
P="$V/bin/python"
"$P" -m pip --version
step() { echo "--- pip install $*"; "$P" -m pip install -q "$@" || echo "FAILED: pip install $*"; }
step "numpy<2.3" pandas pyarrow scipy scikit-learn h5py numba tqdm pyyaml fsspec packaging networkx matplotlib seaborn \
  plotly click lxml pyteomics rdkit ase huggingface_hub
step matchms umap-learn pynndescent igraph pandarallel wandb
step lightning-utilities
step --no-deps pytorch-lightning torchmetrics
step "pandas>=2.2,<2.3" "pyarrow<20"   # pandarallel imports pandas internals that pandas 3 removed
step pyopenms pytest                    # dreams.utils.io imports pyopenms at module level
# The DreaMS checkpoints unpickle classes of the `msml` namespace: the legacy-architectures package DreaMS's own
# setup.py requires (same authors). Downloaded once next to the DreaMS code, sha256 printed for SOURCES.md.
MS="$ROOT/data/external/dreams/msml_legacy_architectures-main.tar.gz"
if [ ! -s "$MS" ]; then
  curl -fsSL --cacert "$PIP_CERT" -o "$MS.part" \
    https://codeload.github.com/roman-bushuiev/msml_legacy_architectures/tar.gz/refs/heads/main
  mv -n "$MS.part" "$MS"
  echo "downloaded $(date -u +%Y-%m-%dT%H:%MZ) $(stat -c %s "$MS") bytes"
fi
sha256sum "$MS"
step --no-deps "$MS"
echo "--- import check"
cd "$ROOT/code"
export PYTHONPATH="$D:$ROOT/pydeps" OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} WANDB_MODE=disabled
export MPLCONFIGDIR="$ROOT/runs/$SLURM_JOB_ID/mpl" NUMBA_CACHE_DIR="$ROOT/runs/$SLURM_JOB_ID/numba_cache"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
"$P" - <<'EOF'
import importlib, sys
print(sys.version)
for m in ['numpy', 'torch', 'pandas', 'pyarrow', 'pytorch_lightning', 'matchms', 'umap', 'igraph', 'wandb',
          'dreams.utils.spectra', 'dreams.utils.data', 'dreams.models.dreams.dreams', 'dreams.models.heads.heads']:
    try:
        mod = importlib.import_module(m)
        print('OK  ', m, getattr(mod, '__version__', ''))
    except Exception as e:
        print('FAIL', m, type(e).__name__, str(e)[:400])
EOF
"$P" -m pytest -q tests/test_dreams_embed.py -p no:cacheprovider || echo "FAILED: tests"
"$P" scripts/dreams_embed.py --library data/artifacts/library --rows 0 256 --device cpu --batch 64 \
  --out "$ROOT/runs/$SLURM_JOB_ID/smoke.npy" || echo "FAILED: smoke embedding"
"$P" -m pip freeze > "$ROOT/runs/$SLURM_JOB_ID/dreams_freeze.txt"
wc -l "$ROOT/runs/$SLURM_JOB_ID/dreams_freeze.txt"; du -sh "$V"
echo "fin=$(date -Is)"
