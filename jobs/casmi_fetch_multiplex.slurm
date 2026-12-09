#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fetch-multiplex
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL, partitions 1-6 (GNPS-PROPOGATED; deposited directly in GNPS, CC0 by GNPS
# default; no NIST), approved by the user on 2026-11-28. GNPS publishes no checksums: each file is checked against the
# server's Content-Length (recorded on 2026-11-28, last-modified 2026-11-25). TLS stays verified; an existing file is
# never overwritten. Bytes and sha256 go to runs/$ID/sources_rows.md, to be appended to data/external/SOURCES.md.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
EXT="$ROOT/data/external/gnps/multiplex"
RUN="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$RUN" "$EXT"
ROWS="$RUN/sources_rows.md"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
fetch() {  # dest url bytes
  local dest=$1 url=$2 bytes=$3
  if [ -e "$dest" ]; then echo "skip (exists) $dest"; return 0; fi
  local tmp="$dest.part.$SLURM_JOB_ID"
  if ! curl -fsSL --retry 3 --retry-delay 10 --max-time 3600 -o "$tmp" "$url"; then
    echo "FAILED $url"; return 0
  fi
  if [ "$(stat -c %s "$tmp")" != "$bytes" ]; then
    echo "SIZE MISMATCH $url ($(stat -c %s "$tmp") != $bytes); left as $tmp"; return 0
  fi
  mv -n -- "$tmp" "$dest"
  echo "| gnps/multiplex/${dest##*/} | $url | $(date -u +%Y-%m-%dT%H:%MZ) (job $SLURM_JOB_ID) | $bytes | $(sha256sum "$dest" | cut -d' ' -f1) |" | tee -a "$ROWS"
}
U=https://external.gnps2.org/gnpslibrary
fetch "$EXT/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-1.mgf" $U/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-1.mgf 175964392
fetch "$EXT/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-2.mgf" $U/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-2.mgf 167265970
fetch "$EXT/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-3.mgf" $U/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-3.mgf 169321503
fetch "$EXT/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-4.mgf" $U/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-4.mgf 171331339
fetch "$EXT/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-5.mgf" $U/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-5.mgf 171862197
fetch "$EXT/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-6.mgf" $U/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-6.mgf 76678679
du -sh "$EXT"
echo "fin=$(date -Is)"
