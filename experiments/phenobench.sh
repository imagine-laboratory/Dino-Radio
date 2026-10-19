#!/usr/bin/env bash
# PhenoBench, crop as the target class. Shots stop at 20 because the train
# split holds only 21 field plots; val is the query split because PhenoBench
# withholds its test annotations.
set -uo pipefail
cd "$(dirname "$0")/.."
R=reports/results

ours () {  # ours <encoder>
    local target="$R/ours/phenobench/$1.json"
    if [ -f "$target" ]; then echo "== $1 already done"; return 0; fi
    mkdir -p "$(dirname "$target")"
    echo "== ours $1  $(date -Is)"
    python -u experiments/run_ours.py --config configs/phenobench/ours.yaml \
        --encoders "$1" --out "$target" || echo "!! ours $1 FAILED; continuing"
}

ours dinov2
ours radio
ours resnet50

for mod in rgb depth; do
    echo "### baselines: $mod  $(date -Is)"
    python -u experiments/run_baselines.py --config "configs/phenobench/baselines_${mod}.yaml" \
        || echo "!! baselines $mod FAILED; continuing"
done
echo "### done  $(date -Is)"
