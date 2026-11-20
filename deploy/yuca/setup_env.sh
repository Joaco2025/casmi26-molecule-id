#!/usr/bin/env bash
# Create the project environment on yuca (or any Linux x86_64 box): uv + Python 3.12 + pinned deps.
set -euo pipefail
cd "$(dirname "$0")/../.."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv venv .venv --python 3.12 --allow-existing
uv pip install --python .venv/bin/python -r deploy/yuca/requirements.txt
.venv/bin/python -c "import rdkit, numba, duckdb, pyarrow; print('rdkit', rdkit.__version__)"
.venv/bin/pytest -q
if [ ! -s "$HOME/.kaggle/access_token" ] && [ ! -s "$HOME/.kaggle/kaggle.json" ]; then
  echo "WARNING: no Kaggle credentials in ~/.kaggle (copy access_token from your laptop: see README.md)"
fi
