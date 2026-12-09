#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-mist-fetch
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# MIST (coleygroup, MIT) for the cut-A pairs experiment (reports/lessons/mist_pairs_2026-12-02.md). Approved under the
# user's 2026-11-29 pre-authorisation (public, free, no NIST, host-approved: forum 751373, 757307).
# Downloads, TLS verified, into a NEW directory data/external/mist_23303289/ as few files (nothing extracted on Lustre):
#   Zenodo 23303289: mist_msg_aug.ckpt, mist_msg_noaug.ckpt, msg_compact.tar.gz (md5 checked against the record)
#   GitHub coleygroup/MIST source tarball at a fixed commit
# then sha256 of each. The code is extracted only on the node's local disk to dump its source into ONE text file
# runs/$ID/mist_src_dump.txt (to write the query featurizer against it); nothing is installed.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
DST="$ROOT/code/data/external/mist_23303289"
RUN="$ROOT/runs/${SLURM_JOB_ID:?}"
COMMIT=48e339be6535546c87ba4f6b81a0f787c2e4ac40
[ -e "$DST" ] && { echo "$DST exists; refusing to overwrite" >&2; exit 1; }
mkdir -p "$DST" "$RUN"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
get() {  # name url md5|-
  curl -fsSL --retry 3 --retry-delay 15 --max-time 3000 -o "$DST/$1" "$2"
  echo "ok $1 bytes=$(stat -c %s "$DST/$1") utc=$(date -u +%Y-%m-%dT%H:%MZ)"
  if [ "$3" != "-" ]; then
    got=$(md5sum "$DST/$1" | cut -d' ' -f1)
    [ "$got" = "$3" ] && echo "md5 ok $1" || { echo "MD5 MISMATCH $1 got=$got want=$3" >&2; exit 3; }
  fi
}
Z=https://zenodo.org/api/records/23303289/files
get mist_msg_aug.ckpt "$Z/mist_msg_aug.ckpt/content" 3e92179240e3043733627d720f4b7b86
get mist_msg_noaug.ckpt "$Z/mist_msg_noaug.ckpt/content" 80594e4dfd82d15fb32a3b186e686b6b
get msg_compact.tar.gz "$Z/msg_compact.tar.gz/content" 13e86837ee49ea81e15f3d096cc636ec
get "MIST-${COMMIT:0:7}.tar.gz" "https://codeload.github.com/coleygroup/MIST/tar.gz/$COMMIT" -
(cd "$DST" && sha256sum mist_msg_aug.ckpt mist_msg_noaug.ckpt msg_compact.tar.gz "MIST-${COMMIT:0:7}.tar.gz" > SHA256SUMS)
cat "$DST/SHA256SUMS"
echo "--- msg_compact.tar.gz listing"
tar tzvf "$DST/msg_compact.tar.gz" | head -60
LOC="${TMPDIR:-/tmp}/mist_$SLURM_JOB_ID"
mkdir -p "$LOC"
tar xzf "$DST/MIST-${COMMIT:0:7}.tar.gz" -C "$LOC"
SRC=$(find "$LOC" -maxdepth 1 -mindepth 1 -type d | head -1)
{
  echo "### tree"; (cd "$SRC" && find . -type f | sort)
  for f in $(cd "$SRC" && find . -type f \( -name '*.py' -o -name '*.toml' -o -name '*.yaml' -o -name '*.yml' -o -name '*.md' -o -name '*.sh' -o -name '*.cfg' -o -name '*.txt' \) | sort); do
    echo; echo "### FILE $f"; cat "$SRC/$f"
  done
} > "$RUN/mist_src_dump.txt"
echo "dump $(wc -l < "$RUN/mist_src_dump.txt") lines"
echo "fin=$(date -Is)"
