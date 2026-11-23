#!/bin/bash
#SBATCH -A p082
#SBATCH -J intel-pull
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Competitive-intel step 2 (official Kaggle CLI, public data only): pull the code + metadata of the selected public
# notebooks into $ROOT/runs/$SLURM_JOB_ID/kernels/<owner>__<slug>/ (code only, never run), then list the METADATA
# (no files) of every dataset/model they attach, plus dataset searches by topic. Nothing goes to data/.
set -euo pipefail    # each kaggle call tolerates its own failure via run() (logged)
ROOT=${CASMI_ROOT:-$HOME/casmi26}
K="$ROOT/kaggle-cli-venv/bin/kaggle"
PY="$ROOT/kaggle-cli-venv/bin/python"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT/kernels" "$OUT/datasets" "$OUT/search"
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
run() { echo "+ kaggle $*"; "$K" "$@" || echo "FAILED exit $?: kaggle $*"; }

REFS="heliosli/public-inference-pipeline-v4-final kozykappa/casmi26-lb-0-505
goodpjw2008/enveda-casmi-stack-npx-e180x-1-1-lb-0-505 mathleteutd/casmi26-npx-e180x-aprior-weight-0-65
jnliang/casmi-e068-keep1f-e180x jnliang/casmi-e070-npx-keep1f ozertuu/0-498-casmi26-dual-neural-physical-isomer
alexchilton/casmi26-0-501-what-moved-the-board-68-arms omerfarukmerey/casmi26-0-500-aprior-stack-fr-after-p5-tail
mathleteutd/casmi26-aprior-base-peak-intensity-prior kchuang/casmi26-e278-ars500-nistclean
kchuang/casmi26-e274-aprior-uniq-nistclean kchuang/casmi26-e230-frigid-v6 koushikrudra/casmi26-with-180x
pablodiegoo/enveda-casmi26-starter-notebook rishabhbafnaiiitd/multimodal-ms-ms-e180x-npx-spectral-synthesis
lucifer19/ionwraith-v11-evidence-guided-molecule-id ozertuu/casmi26-gold-baseline-analog-ranker
flexonafft/casmi26-anchored-spectral-network prvsiyan/casmi-fox-analog-propagation
dennis6886/casmi26-0-468-balanced-acquisition-evidence backtracking/casmi26-clean-train-only-frnet-reranker-v2
gloriachen0816/casmi26-0510-trainret alexchilton/casmi26-scorer-train-v80 sachchidanandadaki/casmi26
evgendvorkin/spectra-to-structures-deep-eda-molecular-clues"
for ref in $REFS; do
  d="$OUT/kernels/${ref/\//__}"
  mkdir -p "$d"
  run kernels pull "$ref" -p "$d" -m
done
du -sh "$OUT/kernels"

# Unique dataset / model / kernel sources of the pulled notebooks (metadata JSON only; parsed, never executed).
"$PY" -I - "$OUT/kernels" > "$OUT/sources.tsv" <<'EOF'
import json, pathlib, sys
for m in sorted(pathlib.Path(sys.argv[1]).glob('*/kernel-metadata.json')):
    j = json.loads(m.read_text())
    for kind in ('dataset_sources', 'model_sources', 'kernel_sources', 'competition_sources'):
        for s in j.get(kind) or []:
            print(f"{m.parent.name}\t{kind}\t{s}")
    print(f"{m.parent.name}\tflags\tgpu={j.get('enable_gpu')} internet={j.get('enable_internet')} "
          f"tpu={j.get('enable_tpu')} machine={j.get('machine_shape')}")
EOF
wc -l "$OUT/sources.tsv"
awk -F'\t' '$2=="dataset_sources"{print $3}' "$OUT/sources.tsv" | sort -u | while read -r ds; do
  d="$OUT/datasets/${ds/\//__}"
  mkdir -p "$d"
  run datasets metadata "$ds" -p "$d"
  run datasets files "$ds" -v --page-size 50 > "$d/files.csv"
done
for q in casmi26 casmi enveda e180x npx aprior "pubchem popularity" "spectral library" coconut massspecgym iceberg frigid; do
  run datasets list --search "$q" --sort-by votes -v > "$OUT/search/ds_${q// /_}.csv"
done
echo "fin=$(date -Is)"
