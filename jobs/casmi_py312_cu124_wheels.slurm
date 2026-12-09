#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-py312-wheels
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Offline Python 3.12 / CUDA 12.4 stack for ICEBERG on the Kaggle T4 (docs/gcons_apuesta_gpu.md), downloaded here
# with TLS verified against the system bundle. Sources approved by the user on 2026-11-27:
#   torch 2.4.0+cu124 + its nvidia/triton deps   download.pytorch.org/whl/cu124 (+ PyPI)
#   torch-scatter 2.1.2+pt24cu124                 data.pyg.org/whl/torch-2.4.0+cu124.html
#   dgl 2.4.0 (CUDA 12.4, torch 2.4, py312)        conda.anaconda.org/dglteam/label/th24_cu124 (the DGL team's channel;
#                                                  data.dgl.ai refuses TLS from yuca and from Kaggle)
#   the rest of what ms_pred.iceberg imports      PyPI
# Pins live in a constraints file so no second torch / numpy is pulled. Output: runs/$ID/py312_cu124/ (new dir) with
# every file, SHA256SUMS and the inventory py312_cu124.txt (the marker infer.py looks for).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
D="$ROOT/runs/${SLURM_JOB_ID:?}/py312_cu124"
mkdir -p "$D"
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export PIP_CACHE_DIR="${PIP_CACHE:-$ROOT/runs/$SLURM_JOB_ID/pip_cache}"
CA=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
P="$ROOT/mspred-venv-b/bin/python -m pip download --dest $D --only-binary=:all: --python-version 3.12 --implementation cp --abi cp312 --abi abi3 --abi none"
for p in manylinux_2_28_x86_64 manylinux_2_17_x86_64 manylinux2014_x86_64 manylinux1_x86_64 linux_x86_64 any; do P="$P --platform $p"; done
C="$ROOT/runs/$SLURM_JOB_ID/constraints.txt"
printf '%s\n' 'torch==2.4.0+cu124' 'numpy==1.26.4' 'pandas==2.2.3' 'pyarrow==17.0.0' 'rdkit==2025.3.6' > "$C"
IDX="--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu124"
P="$P --retries 10 --timeout 120"
if [ -n "${SEED:-}" ]; then   # torch-step files of an earlier run of this job (same pins): pip skips what is there
  for f in $( [ -n "${SEED_ALL:-}" ] && echo "$SEED"/*.whl "$SEED"/*.tar.bz2 || echo "$SEED"/{torch-,triton-,nvidia_,sympy-,mpmath-,networkx-,jinja2-,[Mm]arkup[Ss]afe-,filelock-,fsspec-,typing_extensions-,setuptools-}* ); do
    [ -f "$f" ] && { ln "$f" "$D/" 2>/dev/null || cp "$f" "$D/"; }
  done
  echo "seeded from $SEED: $(ls "$D" | wc -l) files"
fi
echo "--- torch"
for i in 1 2 3; do $P $IDX -c "$C" torch==2.4.0+cu124 && break; echo "torch download attempt $i failed"; [ "$i" = 3 ] && exit 1; done
echo "--- torch-scatter"
$P --no-deps -f https://data.pyg.org/whl/torch-2.4.0+cu124.html torch-scatter==2.1.2+pt24cu124
echo "--- what ms_pred.iceberg imports + dgl's declared deps, pinned and --no-deps (no resolver: it backtracked for 40 min, job 2250612)"
for r in numpy==1.26.4 pandas==2.2.3 pyarrow==17.0.0 scipy==1.14.1 rdkit==2025.3.6 pillow==11.0.0 pytz==2024.2 tzdata==2024.2 \
         python-dateutil==2.9.0.post0 six==1.16.0 pytorch-lightning==2.4.0 torchmetrics==1.4.2 lightning-utilities==0.11.8 \
         packaging==24.1 pyyaml==6.0.2 tqdm==4.66.5 h5py==3.12.1 matplotlib==3.9.2 contourpy==1.3.0 cycler==0.12.1 \
         fonttools==4.54.1 kiwisolver==1.4.7 pyparsing==3.2.0 seaborn==0.13.2 multiprocess==0.70.16 dill==0.3.8 einops==0.8.0 \
         platformdirs==4.3.6 requests==2.32.3 charset-normalizer==3.4.0 idna==3.10 urllib3==2.2.3 certifi==2024.8.30 \
         psutil==6.1.0 pydantic==2.9.2 pydantic-core==2.23.4 annotated-types==0.7.0 torchdata==0.8.0 \
         pygmtools==0.6.0 easydict==1.14 appdirs==1.4.4 async-timeout==5.0.1 aiohttp==3.14.5 aiosignal==1.4.0 \
         frozenlist==1.8.0 multidict==7.2.1 yarl==1.25.1 propcache==0.5.4 attrs==26.1.0 aiohappyeyeballs==2.7.1 linsatnet==0.1.3; do
  # pygmtools (imported by ms_pred.iceberg.inten_model) and its deps: versions of the working CPU venv mspred-venv-b
  if $P $IDX --no-deps "$r" >/dev/null 2>"$ROOT/runs/$SLURM_JOB_ID/pip_${r%%=*}.err"; then echo "ok   $r"
  elif "$ROOT/mspred-venv-b/bin/python" -m pip wheel --no-deps --no-binary :all: -w "$D" "$r" >/dev/null 2>>"$ROOT/runs/$SLURM_JOB_ID/pip_${r%%=*}.err"; then
    echo "ok   $r (built from the PyPI sdist with python 3.12)"
  else echo "FAIL $r"; tail -n 3 "$ROOT/runs/$SLURM_JOB_ID/pip_${r%%=*}.err"; fi
done
echo "--- dgl (conda package of the DGL team)"
PKG=dgl-2.4.0.th24.cu124-py312_0.tar.bz2
curl -sS --fail --cacert "$CA" -o "$D/$PKG" "https://conda.anaconda.org/dglteam/label/th24_cu124/linux-64/$PKG"
size=$(stat -c %s "$D/$PKG"); md5=$(md5sum "$D/$PKG" | cut -d' ' -f1)
echo "dgl size=$size md5=$md5 (repodata: 291228305 96aa35fcff3f4e6431c80f2f8dec8fb3)"
[ "$size" = 291228305 ] && [ "$md5" = 96aa35fcff3f4e6431c80f2f8dec8fb3 ] || { echo "dgl package does not match the channel's repodata" >&2; exit 1; }
tar -tjf "$D/$PKG" | grep -E '^lib/python3.12/site-packages/dgl/(__init__.py|libdgl.so|tensoradapter/pytorch/.*so)$' | head
tar -tjf "$D/$PKG" | grep -c 'graphbolt/libgraphbolt_pytorch' || true
echo "--- inventory"
(cd "$D" && ls -1 | grep -v -E '^(SHA256SUMS|py312_cu124.txt)$' > py312_cu124.txt && sha256sum $(cat py312_cu124.txt) > SHA256SUMS)
grep -c . "$D/py312_cu124.txt"
grep -E ' (torch-|torch_scatter|dgl-|numpy-|rdkit-)' "$D/SHA256SUMS"
grep -c -E '^torch-' "$D/py312_cu124.txt" | sed 's/^/torch wheels: /'
du -sh "$D"
echo "fin=$(date -Is)"
