#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-net-probe
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Does a compute node reach the Kaggle API (and the GCS bucket the CLI uploads to)? If PyPI is reachable too,
# install the kaggle CLI into its own venv ($ROOT/kaggle-cli-venv), separate from the project's .venv so the
# reproducible environment is not touched. TLS stays verified everywhere: Python is pointed at the system CA
# bundle (the one curl uses, which trusts UniSon's Fortinet); verification is never disabled.
# Reads no secrets: only checks whether a Kaggle token file exists.
set -euo pipefail   # each probe step below tolerates its own failure
ROOT=${CASMI_ROOT:-$HOME/casmi26}
CA=/etc/pki/tls/certs/ca-bundle.crt
KVENV="$ROOT/kaggle-cli-venv"
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
echo "--- proxies: $(env | grep -i -c -E '^(https?|no)_proxy=') variables"
echo "--- CA bundle: $(ls -la "$CA" 2>&1)"

echo "--- curl (code ssl_verify_result)"
for u in https://www.kaggle.com/api/v1/competitions/list https://storage.googleapis.com \
         https://pypi.org/simple/kaggle/ https://files.pythonhosted.org; do
  printf '%-55s ' "$u"
  curl -sS -o /dev/null -w '%{http_code} %{ssl_verify_result}\n' --max-time 20 "$u" 2>&1 || echo "curl exit $?"
done

echo "--- Python TLS (.venv): certifi vs system bundle"
.venv/bin/python -I - "$CA" <<'EOF'
import ssl, sys, urllib.request, urllib.error
url = "https://www.kaggle.com/api/v1/competitions/list"
def probe(label, ctx):
    try:
        urllib.request.urlopen(url, timeout=20, context=ctx)
        print(f"{label}: OK")
    except urllib.error.HTTPError as e:
        print(f"{label}: TLS OK (HTTP {e.code})")
    except Exception as e:
        print(f"{label}: FAIL {type(e).__name__}: {e}")
try:
    import certifi
    probe("certifi", ssl.create_default_context(cafile=certifi.where()))
except ImportError:
    print("certifi: not installed in .venv")
probe("system", ssl.create_default_context(cafile=sys.argv[1]))
EOF

echo "--- kaggle CLI install"
if curl -sSf -o /dev/null --max-time 20 https://pypi.org/simple/kaggle/; then
  [ -x "$KVENV/bin/pip" ] || .venv/bin/python -m venv "$KVENV"
  # kaggle 2.2.5 imports `six` without declaring it (ModuleNotFoundError at startup, job 2247506): install it too.
  PIP_CERT="$CA" "$KVENV/bin/pip" install --quiet --upgrade pip && \
  PIP_CERT="$CA" "$KVENV/bin/pip" install --quiet kaggle six || echo "pip install FAILED"
  "$KVENV/bin/python" -I -c "import kaggle.cli" && echo "import kaggle.cli OK" || echo "import kaggle.cli FAILED"
  "$KVENV/bin/pip" show kaggle 2>/dev/null | grep -E '^(Name|Version):' || true
  "$KVENV/bin/pip" freeze 2>/dev/null > "$KVENV/freeze.txt" && echo "freeze -> $KVENV/freeze.txt"
else
  echo "PyPI unreachable from $(hostname): install needs a wheel bundle from outside"
fi

echo "--- token (existence only)"
for f in "$HOME/.kaggle/kaggle.json" "$HOME/.kaggle/access_token"; do
  [ -e "$f" ] && echo "exists: $f (perms $(stat -c %a "$f"))" || echo "missing: $f"
done
echo "fin=$(date -Is)"
