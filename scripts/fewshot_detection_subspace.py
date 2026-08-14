"""SubspaceAD-style few-shot detection: score by background-subspace residual.

Adapted from SubspaceAD (Lendering et al., papers_of_interest/SubspaceAD.pdf):
a training-free few-shot *anomaly* detector that models "normal" appearance
as a low-rank PCA subspace of frozen DINOv2 patch features from a handful of
normal images, then scores test patches by their reconstruction residual from
that subspace -- high residual (doesn't fit the normal subspace) means
anomalous.

The reframing onto this project's problem is direct once you notice which
class is scarce: SubspaceAD models the *common* class (normal industrial
parts) and flags deviations as the *rare* class (defects). Here it inverts --
background/leaf texture is the common class, pineapple crowns are the rare,
salient one -- but the mechanism transfers unchanged: model background as a
subspace from the support set's labeled negative patches, and score every
query patch by its residual distance from that subspace. High residual =
does not look like background = crown.

This is a genuinely different model than the rest of this project's few-shot
detector, which is a single prototype-margin direction (mean positive - mean
negative). A subspace captures the *shape* of background variation (lighting,
leaf orientation, shadow, texture direction -- however many principal modes
it actually has), not just its mean, which is a plausible fix for this
project's own named failure mode: "recall is consistently higher than
precision... the method over-reports" (leaf texture is everywhere and not
far from crown texture in a single mean-difference direction).

Runs entirely on features already cached by fewshot_detection.py -- no new
GPU extraction, only `scipy`-free numpy PCA over cached tensors -- so this is
cheap to test regardless of which encoder's cache is passed in.

Usage
-----
    python scripts/fewshot_detection_subspace.py --h5 data/pineapple_960x544.h5 \\
        --cache data/cache/fewshot_448.pt --out reports/fewshot_detection_dino_subspace.json
    python scripts/fewshot_detection_subspace.py --h5 data/pineapple_960x544.h5 \\
        --cache data/cache/fewshot_512_radio.pt --out reports/fewshot_detection_radio_subspace.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (  # noqa: E402
    MODES, descriptors, evaluate, patch_labels, pick_threshold,
)


def fit_subspace(x: np.ndarray, tau: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """x: (N, D) background patch descriptors -> (mean, basis (D, r)).

    r is the smallest rank whose cumulative explained variance exceeds tau,
    matching SubspaceAD's default (Eq. 4 in the paper). Deterministic thin
    SVD, no randomness, no training -- same "nothing fitted but two numbers"
    spirit as the rest of this project's few-shot detector, just a richer
    pair of numbers (a mean and a basis, instead of a mean and a mean).
    """
    mean = x.mean(0)
    xc = x - mean
    # thin SVD: xc is (N, D), N is usually >> D here (hundreds to low
    # thousands of background patches per shot), so this is well-conditioned
    # even at 1-shot without needing SubspaceAD's rotation-augmentation trick.
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2
    cum = np.cumsum(var) / max(var.sum(), 1e-12)
    r = int(np.searchsorted(cum, tau) + 1)
    r = max(1, min(r, vt.shape[0]))
    basis = vt[:r].T  # (D, r), orthonormal columns
    return mean, basis


def residual_score(x: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """(N, D) -> (N,) squared reconstruction residual from the subspace."""
    xc = x - mean
    proj = xc @ basis
    recon = proj @ basis.T
    return ((xc - recon) ** 2).sum(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--cache", type=Path, required=True,
                     help="cached features from fewshot_detection.py, any encoder")
    ap.add_argument("--tau", type=float, default=0.99, help="PCA explained-variance threshold")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with h5py.File(args.h5, "r") as h5:
        block = h5["block"][:]
    from src.data.pineapple import PineappleH5
    tr = PineappleH5(args.h5, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    print(f"loading cached features from {args.cache}")
    b = torch.load(args.cache, weights_only=False)
    rtr, dtr, btr, rva, dva, bva, grid = (b["rtr"], b["dtr"], b["btr"], b["rva"],
                                          b["dva"], b["bva"], b["grid"])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    print(f"grid {grid}x{grid}; peak separation {min_dist}, tau={args.tau}")

    desc_tr = {m: descriptors(rtr, dtr, m) for m in MODES}
    desc_va = {m: descriptors(rva, dva, m).flatten(0, 2).numpy() for m in MODES}
    va_shape = (len(rva), grid, grid)

    results = {m: {} for m in MODES}
    header = f"\n{'shots':>6} " + " | ".join(f"{m:^30}" for m in MODES)
    print(header)
    print(f"{'':>6} " + " | ".join(f"{'F1':>7}{'R':>7}{'P':>7}{'cMAE':>8}{'rank':>6}" for _ in MODES))
    print("-" * len(header))

    for n_shot in args.shots:
        per = {m: [] for m in MODES}
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            blocks = rng.permutation(np.unique(tr_block))[:n_shot]
            pick = np.array([rng.choice(np.nonzero(tr_block == b_)[0]) for b_ in blocks])
            sup_boxes = [btr[i] for i in pick]
            ls = np.stack([patch_labels(x, grid) for x in btr])[pick].ravel()

            for m in MODES:
                fs = desc_tr[m][pick].flatten(0, 2).numpy()
                neg = fs[ls == 0]
                if len(neg) < 8:  # not enough background to fit a subspace
                    continue
                mean, basis = fit_subspace(neg, args.tau)

                sup_resid = residual_score(fs, mean, basis).reshape(len(pick), grid, grid)
                thr = pick_threshold(list(sup_resid), sup_boxes, min_dist)
                q_resid = residual_score(desc_va[m], mean, basis).reshape(va_shape)
                r = evaluate(list(q_resid), bva, min_dist, thr)
                r["threshold"] = thr
                r["rank"] = basis.shape[1]
                per[m].append(r)

            print(f"  seed {seed} done ({n_shot}-shot)", end="\r", flush=True)

        cells = []
        for m in MODES:
            rs = per[m]
            if not rs:
                cells.append(f"{'--':>7}{'--':>7}{'--':>7}{'--':>8}{'--':>6}")
                continue
            agg = {k: float(np.mean([x[k] for x in rs]))
                   for k in ("f1", "recall", "precision", "count_mae")}
            agg["f1_std"] = float(np.std([x["f1"] for x in rs]))
            agg["rank"] = float(np.mean([x["rank"] for x in rs]))
            results[m][str(n_shot)] = agg
            cells.append(f"{agg['f1']:7.3f}{agg['recall']:7.3f}"
                         f"{agg['precision']:7.3f}{agg['count_mae']:8.2f}{agg['rank']:6.0f}")
        print(f"{n_shot:6d} " + " | ".join(cells), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "grid": int(grid), "min_dist": int(min_dist), "seeds": args.seeds,
        "tau": args.tau, "n_val_images": len(bva), "n_val_boxes": int(sum(len(x) for x in bva)),
        "method": "SubspaceAD-style background-subspace residual (adapted from "
                  "papers_of_interest/SubspaceAD.pdf), same detector otherwise "
                  "(peaks/match/evaluate/pick_threshold unchanged)",
        "matching": "prediction counts when its centre lands inside a ground-truth box",
        "threshold_source": "support images only",
        "results": results,
    }, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
