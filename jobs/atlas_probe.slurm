#!/bin/bash
#SBATCH -A p082
#SBATCH -J atlas-probe
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Read-only probe of the ICEBERG PubChem atlas (iceberg-ms.mit.edu; approved by the user on 2026-11-24 as "probe
# first"): can a compute node reach it with TLS verified, what does it serve without an account, and how is the
# download organised? Saves only small public text pages (site HTML, the WebUI repo README and file tree) into
# runs/$ID/docs (new dir). No atlas data is downloaded and no credentials are used or created.
# TLS verification is never disabled: a certificate failure is reported as it is (curl exit 60), not worked around.
# EXTRA_URLS: optional space-separated list of further public pages to save (name=url).
set -euo pipefail   # every probe tolerates its own failure with "|| echo"
ROOT=${CASMI_ROOT:-$HOME/casmi26}
DOCS="$ROOT/runs/${SLURM_JOB_ID:?}/docs"
mkdir -p "$DOCS"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
for u in https://iceberg-ms.mit.edu/ http://iceberg-ms.mit.edu/ https://iceberg-ms.mit.edu/dav/ \
         https://github.com/rogerwwww/iceberg-atlas-webui; do
  printf '%-52s ' "$u"
  curl -sS -o /dev/null -w '%{http_code} ssl=%{ssl_verify_result} %{size_download}B %{time_total}s redirect=%{redirect_url}\n' \
    --max-time 30 "$u" 2>&1 || echo "curl exit $?"
done
echo "--- certificate issuer seen by this node"
curl -sS -v -o /dev/null --max-time 30 https://iceberg-ms.mit.edu/ 2>&1 | grep -i "issuer:\|subject:\|SSL certificate verify" || true
echo "--- headers of /dav/ without credentials"
curl -sS -I --max-time 30 https://iceberg-ms.mit.edu/dav/ 2>&1 | head -n 15 || echo "curl exit $?"
get() {  # name url
  printf 'save %-28s ' "$1"
  curl -sS -L --max-time 60 -o "$DOCS/$1" -w '%{http_code} %{size_download}B\n' "$2" 2>&1 || echo "curl exit $?"
}
get atlas_index.html https://iceberg-ms.mit.edu/
get webui_README_main.md https://raw.githubusercontent.com/rogerwwww/iceberg-atlas-webui/main/README.md
get webui_README_master.md https://raw.githubusercontent.com/rogerwwww/iceberg-atlas-webui/master/README.md
get webui_repo.json https://api.github.com/repos/rogerwwww/iceberg-atlas-webui
get webui_tree_main.json "https://api.github.com/repos/rogerwwww/iceberg-atlas-webui/git/trees/main?recursive=1"
for kv in ${EXTRA_URLS:-}; do get "${kv%%=*}" "${kv#*=}"; done
ls -la "$DOCS"
echo "fin=$(date -Is)"
