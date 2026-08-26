#!/usr/bin/env bash
# Everything the paper reports, in order. Each stage is resumable, so this can
# be re-invoked after an interruption. Expect days on one GPU: the feature
# caches dominate the first run and are reused afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."

bash experiments/pineapple.sh
bash experiments/ablations.sh
bash experiments/apple.sh
bash experiments/phenobench.sh

echo "### tables, figures and the per-seed CSVs  $(date -Is)"
python analysis/export_csv.py
python analysis/figures.py
python analysis/tables.py
python analysis/spaces_tables.py --dataset all
echo "### done  $(date -Is)"
