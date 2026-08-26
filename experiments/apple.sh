#!/usr/bin/env bash
# AmodalAppleSize, five seeds. The released sensor depth is noisy and 24.5%
# invalid, so the paper also reports predicted depth; run replace_depth.py
# first and point configs/apple/ours.yaml at the _da3 file to reproduce that.
set -uo pipefail
cd "$(dirname "$0")/.."

ours () {
    local suffix="$1"; shift
    local target="reports/amodal_apple_cropped_5seed/ours_otsu${suffix}.json"
    if [ -f "$target" ]; then echo "== ours${suffix} already done"; return 0; fi
    echo "== ours${suffix} ($*)  $(date -Is)"
    python -u experiments/run_ours_apple.py --config configs/apple/ours.yaml \
        --encoders "$@" --out "$target" || echo "!! ours${suffix} FAILED; continuing"
}

mkdir -p reports/amodal_apple_cropped_5seed
ours ""             dinov2 radio
ours "_radiodino"   radiodino
ours "_radioclip"   radioclip
ours "_radiosiglip" radiosiglip
ours "_radiosam"    radiosam

for mod in rgb depth; do
    echo "### baselines: $mod  $(date -Is)"
    python -u experiments/run_baselines.py --config "configs/apple/baselines_${mod}.yaml" \
        || echo "!! baselines $mod FAILED; continuing"
done
echo "### done  $(date -Is)"
