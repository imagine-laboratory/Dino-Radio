#!/usr/bin/env bash
# PhenoBench, crop as the target class. Shots stop at 20 because the train
# split holds only 21 field plots; val is the query split because PhenoBench
# withholds its test annotations.
set -uo pipefail
cd "$(dirname "$0")/.."

ours () {
    local suffix="$1"; shift
    local target="reports/phenobench_otsu${suffix}.json"
    if [ -f "$target" ]; then echo "== ours${suffix} already done"; return 0; fi
    echo "== ours${suffix} ($*)  $(date -Is)"
    python -u experiments/run_ours.py --config configs/phenobench/ours.yaml \
        --encoders "$@" --out "$target" || echo "!! ours${suffix} FAILED; continuing"
}

ours ""             dinov2 radio
ours "_radiodino"   radiodino
ours "_radioclip"   radioclip
ours "_radiosiglip" radiosiglip
ours "_radiosam"    radiosam

for mod in rgb depth; do
    echo "### baselines: $mod  $(date -Is)"
    python -u experiments/run_baselines.py --config "configs/phenobench/baselines_${mod}.yaml" \
        || echo "!! baselines $mod FAILED; continuing"
done
echo "### done  $(date -Is)"
