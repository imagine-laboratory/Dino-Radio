"""Object statistics of the three evaluation splits (Section 5.3).

Box sizes are measured on the 544x544 crops every method sees, in cells of
the 32x32 feature grid (17 pixels each): how large the objects are, how much
their size varies, how many fall below one cell, and how crowded they are.
For AmodalAppleSize the annotated visibility gives the share of occluded fruit.

    python analysis/object_statistics.py

Needs the datasets (paths.local.yaml) but no GPU.
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np

from odfund import paths
from odfund.data.h5 import PineappleH5

GRID = 32
SIZE = 544
CELL = SIZE / GRID


def statistics(h5_path, split: str) -> dict:
    dataset = PineappleH5(h5_path, split, size=SIZE, augment=False, render_box_targets=False)
    sides, counts, overlapping = [], [], []
    for i in range(len(dataset)):
        if not dataset._has_labels[dataset.indices[i]]:
            continue
        # crop-normalised (cx, cy, w, h) -> pixel corners
        b = np.asarray(dataset[i]["boxes"], dtype=np.float64).reshape(-1, 4) * SIZE
        if not len(b):
            continue
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        sides += list(np.sqrt(np.clip(b[:, 2] * b[:, 3], 1, None)))
        counts.append(len(b))
        for j in range(len(xyxy)):
            others = np.delete(xyxy, j, axis=0)
            ix = np.clip(np.minimum(xyxy[j, 2], others[:, 2]) - np.maximum(xyxy[j, 0], others[:, 0]), 0, None)
            iy = np.clip(np.minimum(xyxy[j, 3], others[:, 3]) - np.maximum(xyxy[j, 1], others[:, 1]), 0, None)
            overlapping.append(bool((ix * iy > 0).any()))
    side = np.asarray(sides)
    out = {
        "images": len(counts), "objects": len(side),
        "objects_per_image": float(np.mean(counts)),
        "median_side_cells": float(np.median(side) / CELL),
        "size_spread_p90_p10": float(np.percentile(side, 90) / np.percentile(side, 10)),
        "below_one_cell": float(np.mean(side < CELL)),
        "overlapping_another_box": float(np.mean(overlapping)),
    }
    with h5py.File(h5_path, "r") as handle:
        if "box_visibility" in handle:
            visibility = handle["box_visibility"][:]
            visibility = visibility[np.isfinite(visibility)]
            out["visibility_below_half_all_splits"] = float(np.mean(visibility < 0.5))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pineapple", type=paths.dataset,
                        default=paths.dataset("pineapple_960x544.h5"))
    parser.add_argument("--apple", type=paths.dataset,
                        default=paths.dataset("AmodalAppleSize_RGB-D/amodal_apple_content_544_da3.h5"))
    parser.add_argument("--phenobench", type=paths.dataset,
                        default=paths.dataset("phenobench_544.h5"))
    args = parser.parse_args()
    for name, path, split in (("Pineapple Plantation", args.pineapple, "test"),
                              ("AmodalAppleSize", args.apple, "test"),
                              ("PhenoBench", args.phenobench, "val")):
        s = statistics(path, split)
        print(f"{name} ({split}): {s['objects']} objects in {s['images']} images, "
              f"{s['objects_per_image']:.1f} per image")
        print(f"  median box side {s['median_side_cells']:.1f} cells, size spread "
              f"(p90/p10) {s['size_spread_p90_p10']:.1f}x, below one cell "
              f"{100 * s['below_one_cell']:.0f}%, overlapping another box "
              f"{100 * s['overlapping_another_box']:.0f}%")
        if "visibility_below_half_all_splits" in s:
            print(f"  at least half occluded (annotated visibility < 0.5, all splits): "
                  f"{100 * s['visibility_below_half_all_splits']:.0f}%")


if __name__ == "__main__":
    main()
