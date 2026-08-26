#!/usr/bin/env bash
# Pineapple, test split, five seeds: the paper's main table and figures.
#
# Every stage skips whatever already has a result, so an interrupted run
# resumes by re-invoking this script.
set -uo pipefail
cd "$(dirname "$0")/.."

ours () {  # ours <output suffix> <encoder...>
    local suffix="$1"; shift
    local target="reports/fewshot_multiseed_otsu_test${suffix}.json"
    if [ -f "$target" ]; then echo "== ours${suffix} already done"; return 0; fi
    echo "== ours${suffix} ($*)  $(date -Is)"
    python -u experiments/run_ours.py --config configs/pineapple/ours.yaml \
        --encoders "$@" --out "$target" \
        || echo "!! ours${suffix} FAILED; continuing"
}

echo "### ours: DINOv2-B, AM-RADIO, and RADIO's four readout heads"
ours ""             dinov2 radio
ours "_radiodino"   radiodino
ours "_radioclip"   radioclip
ours "_radiosiglip" radiosiglip
ours "_radiosam"    radiosam

for mod in rgb depth; do
    echo "### baselines: $mod  $(date -Is)"
    python -u experiments/run_baselines.py --config "configs/pineapple/baselines_${mod}.yaml" \
        || echo "!! baselines $mod FAILED; continuing"
done

echo "### done  $(date -Is)"
