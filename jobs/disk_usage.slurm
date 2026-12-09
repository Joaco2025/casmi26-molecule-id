#!/bin/bash
#SBATCH -A p082
#SBATCH -J disk-usage
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Read-only survey of what uses the user's Lustre quota (du runs here, never on the login node). Deletes nothing.
set -uo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
echo "== home, primer nivel"; du -sh "$HOME"/* "$HOME"/.[a-zA-Z]* 2>/dev/null | sort -rh | head -25
echo "== casmi26, primer nivel"; du -sh "$ROOT"/* 2>/dev/null | sort -rh
echo "== casmi26/data"; du -sh "$ROOT"/data/* "$ROOT"/data/artifacts/* 2>/dev/null | sort -rh | head -30
echo "== runs, los 45 mayores"; du -s "$ROOT"/runs/* 2>/dev/null | sort -rn | head -45 | awk '{printf "%.2f GB\t%s\n", $1/1048576, $2}'
echo "== runs: zips de submission"; find "$ROOT/runs" -maxdepth 2 -name "casmi26_submission_*.zip" -printf "%s\t%p\n" 2>/dev/null | awk '{printf "%.2f GB\t%s\n", $1/1073741824, $2}'
echo "== runs: arboles desempaquetados junto al zip"; for d in "$ROOT"/runs/*/casmi26_submission_*/; do [ -d "$d" ] && du -sh "$d"; done 2>/dev/null
echo "== runs: numba_cache total"; du -sc "$ROOT"/runs/*/numba_cache 2>/dev/null | tail -1 | awk '{printf "%.2f GB\n", $1/1048576}'
echo "== code: _to_delete, kaggle/assets, logs"; du -sh "$ROOT"/code/_to_delete "$ROOT"/code/kaggle/assets "$ROOT"/code/kaggle/assets/* "$ROOT"/code/logs 2>/dev/null
echo "== enlaces duros: assets cuentan una sola vez"; du -sh "$ROOT"/data/artifacts "$ROOT"/code/kaggle/assets 2>/dev/null | tail -2
echo "fin=$(date -Is)"
