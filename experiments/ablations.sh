#!/usr/bin/env bash
# Component ablation on the pineapple test split, same five seeds as the main
# table.  Condition (d), whitened prototype + fitted class count, is the main
# run itself and is not repeated here.
set -uo pipefail
cd "$(dirname "$0")/.."

run () {  # run <tag> <flags...>
    local tag="$1"; shift
    local target="reports/ablation_pineapple_${tag}.json"
    if [ -f "$target" ]; then echo "== $tag already done"; return 0; fi
    echo "== $tag ($*)  $(date -Is)"
    python -u experiments/run_ours.py --config configs/pineapple/ours.yaml \
        "$@" --out "$target" || echo "!! $tag FAILED; continuing"
}

run a_cosine_c2    --prototype cosine   --otsu-classes 2
run b_cosine_cauto --prototype cosine   --otsu-classes auto
run c_whitened_c2  --prototype whitened --shrinkage auto --otsu-classes 2
run e_whitened_a015 --prototype whitened --shrinkage 0.15 --otsu-classes auto

echo "### shuffled-depth control  $(date -Is)"
python -u analysis/depth_diagnostics.py --query-split test --prototype whitened \
    --otsu-classes auto --out reports/depth_alignment_control_test.json \
    || echo "!! depth control FAILED"
echo "### done  $(date -Is)"
