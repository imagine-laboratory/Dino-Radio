#!/usr/bin/env bash
# AmodalAppleSize, five seeds, with Depth Anything 3 depth (the released sensor
# depth is noisy and 24.5% invalid): build the _da3 file with
# odfund/data/builders/replace_depth.py first.
set -uo pipefail
cd "$(dirname "$0")/.."
R=reports/results

ours () {  # ours <encoder>
    local target="$R/ours/apple/$1.json"
    if [ -f "$target" ]; then echo "== $1 already done"; return 0; fi
    mkdir -p "$(dirname "$target")"
    echo "== ours $1  $(date -Is)"
    python -u experiments/run_ours_apple.py --config configs/apple/ours.yaml \
        --encoders "$1" --out "$target" || echo "!! ours $1 FAILED; continuing"
}

ours dinov2
ours radio
ours resnet50

for config in baselines_rgb baselines_depth_da3_geco2 baselines_depth_da3_pet_dino; do
    echo "### baselines: $config  $(date -Is)"
    python -u experiments/run_baselines.py --config "configs/apple/${config}.yaml" \
        || echo "!! $config FAILED; continuing"
done
echo "### done  $(date -Is)"
