#!/usr/bin/env bash
# Ablations on all three datasets (DINOv2-B, five seeds) and the shuffled-depth
# control on pineapple.  The full method itself is ours/<dataset>/dinov2.json,
# written by the dataset scripts; run them first.
set -uo pipefail
cd "$(dirname "$0")/.."
R=reports/results
declare -A RUNNER=(
    [pineapple]="experiments/run_ours.py --config configs/pineapple/ours.yaml"
    [apple]="experiments/run_ours_apple.py --config configs/apple/ours.yaml"
    [phenobench]="experiments/run_ours.py --config configs/phenobench/ours.yaml"
)

run () {  # run <dataset> <condition> <flags...>
    local dataset="$1" condition="$2"; shift 2
    local target="$R/ablations/$dataset/$condition.json"
    if [ -f "$target" ]; then echo "== $dataset $condition already done"; return 0; fi
    mkdir -p "$(dirname "$target")"
    echo "== $dataset $condition ($*)  $(date -Is)"
    python -u ${RUNNER[$dataset]} --encoders dinov2 "$@" --out "$target" \
        || echo "!! $dataset $condition FAILED; continuing"
}

for d in pineapple apple phenobench; do
    # Table 4: the prototype and Otsu components; (d) is the full method
    run $d proto_cosine_c2     --prototype cosine --otsu-classes 2
    run $d proto_cosine_fitted --prototype cosine
    run $d proto_whitened_c2   --otsu-classes 2
    run $d proto_alpha015      --shrinkage 0.15
    # Figure 5: decoder stages added in turn; the last stage is the full method
    run $d ladder0_cc_rawbox      --no-merge --no-box-correction --acceptance none
    run $d ladder1_merge          --no-box-correction --acceptance none
    run $d ladder2_box_correction --acceptance none
    run $d ladder3_quality_filter --acceptance quality
    # not in the paper: leave-one-out stages and a linear-probe readout
    run $d loo_no_merge          --no-merge
    run $d loo_no_box_correction --no-box-correction
    run $d proto_logistic_probe  --prototype logistic
done

echo "### Table 3: shuffled-depth control  $(date -Is)"
for e in dinov2 radio; do
    target="$R/control/pineapple/depth_control_$e.json"
    if [ -f "$target" ]; then echo "== control $e already done"; continue; fi
    mkdir -p "$(dirname "$target")"
    python -u analysis/depth_diagnostics.py --main "$R/ours/pineapple/$e.json" \
        --encoders "$e" --shots 1 2 4 10 20 40 --seeds 5 --query-split test \
        --prototype whitened --otsu-classes auto --skip-qualitative --out "$target" \
        || echo "!! control $e FAILED; continuing"
done
echo "### done  $(date -Is)"
