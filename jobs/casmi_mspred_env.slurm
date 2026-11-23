#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-mspred-env
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Separate CPU environment for ms-pred (ICEBERG / GLACIER; resource E1, approved 2026-11-23), so the project's
# reproducible .venv and pydeps are not touched: $ROOT/mspred-venv (created only if absent).
# torch 2.2.1 (CPU; the newest torch the PyPI dgl 2.1.0 wheel ships libgraphbolt for) + dgl 2.1.0 from PyPI: data.dgl.ai (the wheels ms-pred pins for torch 2.6) is unreachable from
# yuca, and the PyPI dgl wheel only ships its C++ libraries for torch <= 2.2. TLS is verified with the system bundle.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
V="$ROOT/${VENV_NAME:-mspred-venv-b}"   # mspred-venv (first attempt) has ray installed, which breaks ms_pred imports
M="$ROOT/external_code/ms-pred-e2fc3a9"
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export PIP_CACHE_DIR="$ROOT/runs/${SLURM_JOB_ID:?}/pip_cache"
mkdir -p "$PIP_CACHE_DIR"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
if [ ! -x "$V/bin/python" ]; then "$ROOT/code/.venv/bin/python" -m venv "$V"; fi
P="$V/bin/python"
"$P" -m pip --version
step() { echo "--- pip install $*"; "$P" -m pip install -q "$@" || echo "FAILED: pip install $*"; }
step torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
step "numpy<2" pandas scipy scikit-learn pyyaml tqdm h5py omegaconf einops pathos platformdirs matplotlib seaborn \
  cython pubchempy "rdkit==2025.3.*" lightgbm joblib multiprocess
step dgl==2.1.0
step torch-scatter -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
step pytorch-lightning pygmtools linsatnet
step torchdata==0.7.1   # the release paired with torch 2.2; newer ones import torch.utils._import_utils
# ray is deliberately NOT installed: ms_pred.nn_utils tolerates its absence, and ray 2.60 fails to import tune here
step msbuddy
step pydantic "pandas<3" "pyarrow==17.0.0"   # pyarrow 26 does not import next to numpy 1.26
echo "--- import check"
PYTHONPATH="$M/src" "$P" - <<'EOF'
import importlib, sys
print(sys.version)
for m in ['torch', 'numpy', 'pandas', 'pyarrow', 'rdkit', 'dgl', 'torch_scatter', 'pytorch_lightning', 'pygmtools', 'LinSATNet',
          'ms_pred', 'ms_pred.common', 'ms_pred.magma.fragmentation', 'ms_pred.iceberg.gen_model',
          'ms_pred.iceberg.inten_model', 'ms_pred.iceberg.joint_model', 'ms_pred.iceberg.iceberg_elucidation',
          'ms_pred.glacier.joint_model', 'ms_pred.glacier.dataset']:
    try:
        mod = importlib.import_module(m)
        print('OK  ', m, getattr(mod, '__version__', ''))
    except Exception as e:
        print('FAIL', m, type(e).__name__, str(e)[:300])
EOF
"$P" -m pip freeze > "$ROOT/runs/$SLURM_JOB_ID/mspred_freeze.txt"
wc -l "$ROOT/runs/$SLURM_JOB_ID/mspred_freeze.txt"; du -sh "$V"
echo "fin=$(date -Is)"
