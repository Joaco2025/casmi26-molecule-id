#!/bin/bash
#SBATCH -A p082
#SBATCH -J intel-trainlibs
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Competitive intel: which source libraries does train.parquet contain (spectra, structures, instruments)?
# Reads two columns only; writes $ROOT/runs/$SLURM_JOB_ID/train_libs.tsv (new dir). No network.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
.venv/bin/python -I - "$ROOT/data/train.parquet" "$OUT/train_libs.tsv" <<'EOF'
import sys
import pyarrow.parquet as pq
src, out = sys.argv[1], sys.argv[2]
cols = [c for c in ('ingest_lib', 'inchikey14', 'instrument_type', 'instrument') if c in pq.read_schema(src).names]
t = pq.read_table(src, columns=cols).to_pandas()
g = t.groupby('ingest_lib').agg(spectra=('inchikey14', 'size'), structures=('inchikey14', 'nunique'))
only = t.groupby('inchikey14').ingest_lib.nunique()
t['only_this_lib'] = t.inchikey14.map(only).eq(1)
g['structures_only_here'] = t[t.only_this_lib].groupby('ingest_lib').inchikey14.nunique()
g = g.sort_values('spectra', ascending=False)
g.to_csv(out, sep='\t')
print(g.to_string()); print('total structures', t.inchikey14.nunique(), 'columns', cols)
EOF
echo "fin=$(date -Is)"
