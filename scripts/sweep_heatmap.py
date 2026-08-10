"""Pick the centre-blob width by measuring what survives the latent bottleneck.

The box branch only works if the rendered label maps can be *read back out*
after passing through the model. RAE's latent is a token grid, and structure
finer than one cell has no reliable place to live -- the decoder would have to
hallucinate its exact position.

Which column applies depends on the input resolution:

  grid16     RAE at 256 -> 224 -> DINOv2 patch-14 -> 16x16 = 256 tokens
  grid32     RAE at 512 -> 448 -> DINOv2 patch-14 -> 32x32 = 1024 tokens

**grid32 is the operative column** for the project's 512 default; grid16 is
what the smaller latent would cost. Both are pessimistic -- a trained decoder
has 768 channels per cell and the RGB image to lean on, so it should beat the
bilinear upsampling simulated here -- but they separate "representable in
principle" from "not".

  clean      render -> decode, no bottleneck (an upper bound)

Usage
-----
    python scripts/sweep_heatmap.py --h5 data/pineapple_960x544.h5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5, decode_boxes  # noqa: E402
from scripts.inspect_h5 import round_trip_quality  # noqa: E402


def bottleneck(x: np.ndarray, grid: int) -> np.ndarray:
    t = torch.from_numpy(x)[None]
    lo = F.adaptive_avg_pool2d(t, grid)
    return F.interpolate(lo, size=x.shape[-1], mode="bilinear", align_corners=False)[0].numpy()


def evaluate(ds: PineappleH5, picks: list[int], grid: int | None) -> dict:
    tp = fp = fn = 0
    ious = []
    for i in picks:
        s = ds[i]
        gt = s["boxes"].numpy()
        if len(gt) == 0:
            continue
        heat = s["heat"].numpy()
        size_map = s["size_map"].numpy()
        if grid is not None:
            heat = bottleneck(heat, grid)
            size_map = bottleneck(size_map, grid)
        dec, _ = decode_boxes(heat, size_map, threshold=0.3)
        q = round_trip_quality(gt, dec)
        tp += q["matched"]
        fn += len(gt) - q["matched"]
        fp += max(0, len(dec) - q["matched"])
        ious.append(q["mean_iou"])
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {
        "recall": recall,
        "precision": precision,
        "f1": 2 * recall * precision / max(recall + precision, 1e-9),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    configs = [("cornernet", 0.0)] + [
        ("proportional", s) for s in (0.15, 0.20, 0.25, 0.30, 0.40)
    ]

    print(f"{args.split}: matching decoded boxes against ground truth at IoU 0.5\n")
    header = f"{'sigma':>22} | {'clean':^22} | {'grid16':^22} | {'grid32':^22}"
    print(header)
    print(f"{'':>22} | {'R':>6}{'P':>6}{'F1':>6}{'IoU':>5} | "
          f"{'R':>6}{'P':>6}{'F1':>6}{'IoU':>5} | {'R':>6}{'P':>6}{'F1':>6}{'IoU':>5}")
    print("-" * len(header))

    for mode, scale in configs:
        ds = PineappleH5(args.h5, args.split, size=args.size, augment=False,
                         sigma_mode=mode, sigma_scale=scale)
        annotated = [i for i in range(len(ds)) if ds._has_labels[ds.indices[i]]][: args.n]
        name = mode if mode == "cornernet" else f"proportional {scale:.2f}"
        cells = []
        for grid in (None, 16, 32):
            r = evaluate(ds, annotated, grid)
            cells.append(f"{r['recall']:6.3f}{r['precision']:6.3f}"
                         f"{r['f1']:6.3f}{r['mean_iou']:5.2f}")
        print(f"{name:>22} | {cells[0]} | {cells[1]} | {cells[2]}")

    print("\ngrid32 is the operative column at the project's 512px RAE input; grid16")
    print("is what dropping to 256px would cost. A config that collapses in the")
    print("column you are using will not produce readable boxes on generated samples.")


if __name__ == "__main__":
    main()
