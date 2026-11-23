#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ext-probe
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Can a compute node reach the hosts of the approved external resources (E1-E3) with TLS verified? Also saves the
# small text indexes needed to pin exact URLs (READMEs, Zenodo/GitHub API JSON) into runs/$ID/docs (new dir).
# TLS verification is never disabled: a certificate failure is reported as it is (curl exit 60), not worked around.
set -euo pipefail   # every probe tolerates its own failure with "|| echo"
ROOT=${CASMI_ROOT:-$HOME/casmi26}
DOCS="$ROOT/runs/${SLURM_JOB_ID:?}/docs"
mkdir -p "$DOCS"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
for u in https://github.com/coleygroup/ms-pred https://codeload.github.com https://objects.githubusercontent.com \
         https://zenodo.org/records/10997887 https://huggingface.co/roman-bushuiev/DreaMS \
         https://www.dropbox.com https://external.gnps2.org https://mona.fiehnlab.ucdavis.edu/downloads \
         https://pypi.org/simple/dgl/ https://download.pytorch.org/whl/cpu/ https://data.dgl.ai/wheels/repo.html; do
  printf '%-70s ' "$u"
  curl -sS -L -o /dev/null -w '%{http_code} ssl=%{ssl_verify_result} %{size_download}B %{time_total}s\n' --max-time 30 "$u" 2>&1 \
    || echo "curl exit $?"
done
get() {  # name url
  printf 'save %-28s ' "$1"
  curl -sS -L --max-time 60 -o "$DOCS/$1" -w '%{http_code} %{size_download}B\n' "$2" 2>&1 || echo "curl exit $?"
}
get ms-pred_README.md https://raw.githubusercontent.com/coleygroup/ms-pred/main/README.md
get ms-pred_tree.json "https://api.github.com/repos/coleygroup/ms-pred/git/trees/main?recursive=1"
get ms-pred_LICENSE https://raw.githubusercontent.com/coleygroup/ms-pred/main/LICENSE
get dreams_README.md https://raw.githubusercontent.com/pluskal-lab/DreaMS/main/README.md
get dreams_zenodo.json https://zenodo.org/api/records/10997887
get massbank_zenodo.json https://zenodo.org/api/records/19094990
get massbank_release.json https://api.github.com/repos/MassBank/MassBank-data/releases/latest
get massspecgym_README.md https://raw.githubusercontent.com/pluskal-lab/MassSpecGym/main/README.md
get mona_downloads.html https://mona.fiehnlab.ucdavis.edu/downloads
get mona_predefined.json https://mona.fiehnlab.ucdavis.edu/rest/downloads/predefined
ls -la "$DOCS"
echo "fin=$(date -Is)"
