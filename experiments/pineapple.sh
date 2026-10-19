#!/usr/bin/env bash
# Pineapple, test split, five seeds: the method on both frozen encoders and the
# ResNet-50 control (Tables 2, 5, 6; Figure 4), and both baselines.
#
# Every stage skips whatever already has a result, so an interrupted run
# resumes by re-invoking this script.
set -uo pipefail
cd "$(dirname "$0")/.."
R=reports/results

ours () {  # ours <encoder>
    local target="$R/ours/pineapple/$1.json"
    if [ -f "$target" ]; then echo "== $1 already done"; return 0; fi
    mkdir -p "$(dirname "$target")"
    echo "== ours $1  $(date -Is)"
    python -u experiments/run_ours.py --config configs/pineapple/ours.yaml \
        --encoders "$1" --out "$target" || echo "!! ours $1 FAILED; continuing"
}

ours dinov2
ours radio
ours resnet50     # the non-foundation control of Table 5

for mod in rgb depth; do
    echo "### baselines: $mod  $(date -Is)"
    python -u experiments/run_baselines.py --config "configs/pineapple/baselines_${mod}.yaml" \
        || echo "!! baselines $mod FAILED; continuing"
done
echo "### done  $(date -Is)"
