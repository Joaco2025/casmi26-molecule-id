#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ext-inspect
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Unpack the external code tarballs (ms-pred e2fc3a9, DreaMS main) into $ROOT/external_code (new dirs only, never
# overwritten) and print what is needed to plan the integration: dependency pins, entry points, checkpoint hparams.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
EXT="$ROOT/data/external"
DST="$ROOT/external_code"
mkdir -p "$DST"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
unpack() {  # tarball name
  if [ -e "$DST/$2" ]; then echo "exists $DST/$2"; return 0; fi
  mkdir "$DST/$2"
  tar -xzf "$1" -C "$DST/$2" --strip-components=1
}
unpack "$EXT/ms-pred/ms-pred-e2fc3a9.tar.gz" ms-pred-e2fc3a9
unpack "$EXT/dreams/DreaMS-main.tar.gz" DreaMS-main
M="$DST/ms-pred-e2fc3a9"
D="$DST/DreaMS-main"
echo "===== ms-pred pyproject.toml"; cat "$M/pyproject.toml"
echo "===== ms-pred module files"; ls "$M/src/ms_pred/iceberg" "$M/src/ms_pred/glacier" "$M/src/ms_pred/magma" "$M/src/ms_pred/common" "$M/configs/iceberg" "$M/configs/glacier" || true
echo "===== imports used by iceberg/glacier/magma/common"; grep -rhoE "^(import|from) [a-zA-Z_0-9.]+" "$M/src/ms_pred/iceberg" "$M/src/ms_pred/glacier" "$M/src/ms_pred/magma" "$M/src/ms_pred/common" "$M/src/ms_pred/nn_utils" | sort | uniq -c | sort -rn | head -70
echo "===== iceberg predict_smis.py (head)"; sed -n 1,140p "$M/src/ms_pred/iceberg/predict_smis.py"
echo "===== iceberg_elucidation.yaml"; cat "$M/configs/iceberg/iceberg_elucidation.yaml"
echo "===== cython / C extensions"; find "$M" -name '*.pyx' -o -name '*.c' -o -name 'setup.py' | head -20
echo "===== ckpt hparams"; for f in "$EXT"/ms-pred/ICEBERG_2.1_msg_all/*/hparams.yaml; do echo "--- $f"; cat "$f"; done
echo "===== glacier predict entry (head)"; sed -n 1,170p "$M/src/ms_pred/glacier/predict_smis_joint.py"
echo "===== glacier 02_predict_inten.py"; cat "$M/run_scripts/glacier/02_predict_inten.py" | head -150 || true
echo "===== DreaMS setup"; cat "$D/setup.py" 2>/dev/null || cat "$D/pyproject.toml"
echo "===== DreaMS api (head)"; sed -n 1,120p "$D/dreams/api.py"
echo "===== torch available in pydeps"; "$ROOT/code/.venv/bin/python" -c "import torch, sys; print(torch.__version__, sys.version)"
"$ROOT/code/.venv/bin/python" -c "
import importlib
for m in ['dgl','pytorch_lightning','lightning','torch_geometric','torch_scatter','pygmtools','h5py','yaml','numba','matchms','ray','hdf5plugin','ms_entropy']:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod,'__version__','?'))
    except Exception as e:
        print(m, 'MISSING', type(e).__name__)
"
echo "fin=$(date -Is)"
