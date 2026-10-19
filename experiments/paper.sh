#!/usr/bin/env bash
# Everything the paper reports, in order. Each stage is resumable, so this can
# be re-invoked after an interruption. Expect days on one GPU: the feature
# caches dominate the first run and are reused afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."

bash experiments/pineapple.sh
bash experiments/apple.sh
bash experiments/phenobench.sh
bash experiments/ablations.sh

echo "### per-seed CSVs, tables and figures  $(date -Is)"
python analysis/export_csv.py --results-root reports/results
python analysis/tables.py
python analysis/figures.py
echo "### done  $(date -Is)"
