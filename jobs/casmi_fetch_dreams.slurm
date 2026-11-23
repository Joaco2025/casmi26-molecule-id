#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fetch-dreams
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# DreaMS weights (E2, CC BY 4.0). Job 2248075 failed on the Zenodo API URLs; here each file is tried from the Zenodo
# record URL and then from the authors' Hugging Face repo, and is accepted only if its md5 equals the one published
# in Zenodo record 10997887. TLS verified; existing files are skipped; partial files of earlier jobs are moved to
# code/_to_delete/ (never removed).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
EXT="$ROOT/data/external/dreams"
RUN="$ROOT/runs/${SLURM_JOB_ID:?}"
TRASH="$ROOT/code/_to_delete/fetch_parts_$SLURM_JOB_ID"
mkdir -p "$RUN" "$EXT"
ROWS="$RUN/sources_rows.md"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
for p in "$EXT"/*.part.*; do
  [ -e "$p" ] || continue
  mkdir -p "$TRASH"; ls -la "$p"; mv -n -- "$p" "$TRASH"/
done
fetch() {  # name md5 url...
  local name=$1 md5=$2; shift 2
  local dest="$EXT/$name" tmp="$EXT/$name.part.$SLURM_JOB_ID" rc
  if [ -e "$dest" ]; then echo "skip (exists) $dest"; return 0; fi
  for url in "$@"; do
    rc=0
    curl -fSL --retry 5 --retry-delay 15 --retry-all-errors -C - --max-time 9000 -o "$tmp" "$url" 2>"$RUN/curl_$name.err" || rc=$?
    echo "$url -> curl exit $rc; $(tail -c 300 "$RUN/curl_$name.err" | tr '\r' '\n' | tail -n 1)"
    if [ "$rc" -eq 0 ] && [ "$(md5sum "$tmp" | cut -d' ' -f1)" = "$md5" ]; then
      mv -n -- "$tmp" "$dest"
      echo "| dreams/$name | $url | $(date -u +%Y-%m-%dT%H:%MZ) (job $SLURM_JOB_ID; md5 as Zenodo 10997887) | $(stat -c %s "$dest") | $(sha256sum "$dest" | cut -d' ' -f1) |" | tee -a "$ROWS"
      return 0
    fi
    if [ -e "$tmp" ]; then echo "rejected: $(stat -c %s "$tmp") bytes, md5 $(md5sum "$tmp" | cut -d' ' -f1)"; mkdir -p "$TRASH"; mv -n -- "$tmp" "$TRASH/$name.$RANDOM"; fi
  done
  echo "FAILED $name"
}
fetch ssl_model.ckpt 4deee91dd4486c2b6cbcde1f200b8f50 \
  "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1" \
  https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/ssl_model.ckpt
fetch embedding_model.ckpt 4f6913c242b219b75e667dd1ed5add59 \
  "https://zenodo.org/records/10997887/files/embedding_model.ckpt?download=1" \
  https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/embedding_model.ckpt
ls -la "$EXT"
echo "fin=$(date -Is)"
