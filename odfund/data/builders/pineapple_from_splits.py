"""Pack the released split directories back into the .h5 the experiments read.

This is the path for anyone who downloaded ``pineapple_splits_only.zip`` rather
than the 10 GB packed file: it rebuilds an equivalent .h5 from the PNGs and
YOLO label files.

Reproducibility rests on one detail. The episode draw indexes into the list of
*annotated* rows of the train split, in ascending row order::

    blocks = rng.permutation(np.unique(train_block))[:shot]
    pick   = [rng.choice(np.nonzero(train_block == b)[0]) for b in blocks]

The released directories contain exactly those annotated frames, and this
builder writes them back in ascending original-row order (the ``h5_row`` column
of ``splits.csv``). The unannotated frames the full dataset also carries are
never in ``train_block``, so leaving them out changes nothing: seed *k* selects
the same support images either way. That equality is asserted at the end of
this docstring's companion check in the README, and was verified against the
stored results before release.

    python -m odfund.data.builders.pineapple_from_splits \\
        --splits /path/to/pineapple_splits \\
        --out    $DATA/pineapple_960x544.h5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

SPLIT_ORDER = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--splits", type=Path, required=True,
                    help="directory holding train/ val/ test/ and splits.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    manifest = list(csv.DictReader((args.splits / "splits.csv").open()))
    # Ascending original row order within each split is what keeps the episode
    # draw identical to the one used for the published numbers.
    rows = [r for name in SPLIT_ORDER
            for r in sorted((r for r in manifest if r["split"] == name),
                            key=lambda r: int(r["h5_row"]))]
    n = len(rows)
    first = Image.open(args.splits / rows[0]["split"] / "images"
                       / f"{rows[0]['image_id']}.png")
    width, height = first.size
    print(f"packing {n} frames at {width}x{height} -> {args.out}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out, "w") as h5:
        rgb = h5.create_dataset("rgb", (n, height, width, 3), np.uint8,
                                chunks=(1, height, width, 3))
        depth = h5.create_dataset("depth", (n, height, width), np.uint8,
                                  chunks=(1, height, width))
        box_start = np.zeros(n, np.int64)
        box_count = np.zeros(n, np.int64)
        boxes: list[np.ndarray] = []
        cursor = 0
        for i, r in enumerate(rows):
            base = args.splits / r["split"]
            stem = r["image_id"]
            rgb[i] = np.asarray(Image.open(base / "images" / f"{stem}.png").convert("RGB"))
            depth[i] = np.asarray(Image.open(base / "depth" / f"{stem}.png").convert("L"))
            text = (base / "labels" / f"{stem}.txt").read_text().split("\n")
            box = np.array([[float(v) for v in line.split()[1:5]]
                            for line in text if line.strip()], np.float32).reshape(-1, 4)
            if len(box) != int(r["n_boxes"]):
                raise SystemExit(f"{stem}: {len(box)} boxes on disk, "
                                 f"{r['n_boxes']} in splits.csv")
            box_start[i], box_count[i] = cursor, len(box)
            cursor += len(box)
            boxes.append(box)
            if i % 300 == 0:
                print(f"  {i}/{n}", flush=True)

        h5.create_dataset("boxes", data=np.concatenate(boxes) if boxes
                          else np.zeros((0, 4), np.float32))
        h5.create_dataset("box_start", data=box_start)
        h5.create_dataset("box_count", data=box_count)
        # Every released frame is annotated by construction.
        h5.create_dataset("has_labels", data=np.ones(n, bool))
        for key, column, dtype in (("split", "split", "S5"),
                                   ("image_id", "image_id", "S32"),
                                   ("block", "capture_block", np.int32),
                                   ("session", "session", np.int32),
                                   ("capture_pos", "capture_pos", np.int32)):
            values = [r[column] for r in rows]
            h5.create_dataset(key, data=np.array(
                [v.encode() for v in values] if isinstance(dtype, str)
                else [int(v) for v in values],
                dtype=dtype))
        h5.attrs["box_format"] = "normalised cxcywh (YOLO), relative to the full frame"
        h5.attrs["resolution"] = f"{width}x{height}"
        h5.attrs["built_from"] = "released split directories (annotated frames only)"
        h5.attrs["note"] = ("Row order is ascending original h5_row within each "
                            "split, which preserves the episode draw.")
    print(f"wrote {args.out}  ({sum(box_count)} boxes)")


if __name__ == "__main__":
    main()
