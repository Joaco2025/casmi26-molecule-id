#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-token
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Install a Kaggle token that the user left in a zip: extract it into ~/.kaggle (dir 700, files 600) and move the
# zip there too, so no copy of the secret stays readable elsewhere. Never prints the token: only entry names,
# sizes and permissions. Refuses to overwrite an existing token. Usage:
#   sbatch jobs/kaggle_install_token.slurm /path/to/kaggle_token.zip
set -euo pipefail
umask 077
ZIP=${1:?usage: sbatch jobs/kaggle_install_token.slurm <zip>}
DEST="$HOME/.kaggle"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
[ -f "$ZIP" ] || { echo "zip not found: $ZIP" >&2; exit 2; }
mkdir -p "$DEST" && chmod 700 "$DEST"
mapfile -t ENTRIES < <(unzip -Z1 "$ZIP" | grep -v '/$')
echo "entries: ${ENTRIES[*]}"
n=0
for e in "${ENTRIES[@]}"; do
  base=$(basename -- "$e")
  case "$base" in
    kaggle.json|access_token) ;;
    *) echo "skipping unexpected entry: $e"; continue ;;
  esac
  [ ! -e "$DEST/$base" ] || { echo "refusing to overwrite $DEST/$base" >&2; exit 3; }
  unzip -p "$ZIP" "$e" > "$DEST/$base"
  chmod 600 "$DEST/$base"
  echo "installed $DEST/$base ($(stat -c '%s B, perms %a' "$DEST/$base"))"
  n=$((n + 1))
done
[ "$n" -gt 0 ] || { echo "no kaggle.json or access_token inside the zip; nothing installed" >&2; exit 4; }
mv -n -- "$ZIP" "$DEST/" && chmod 600 "$DEST/$(basename -- "$ZIP")"
echo "zip moved to $DEST/"
ls -la "$DEST" | awk '{print $1, $5, $9}'
echo "fin=$(date -Is)"
