"""Pack PhenoBench into the HDF5 layout the few-shot detector reads.

PhenoBench ships 1024x1024 RGB with pixel-wise semantics and plant instance
masks, but no depth and no boxes.  This builder

  * resizes RGB to the detector's working resolution,
  * carries the semantic and plant-instance masks through at the same size so
    the segmentation ground truth stays available,
  * derives one detection box per *crop* instance, and
  * attaches the Depth Anything 3 prediction written by
    ``scripts/phenobench_depth.py``.

Weeds become background: the detector is single-class, and crop is the
analogue of the pineapple crown and the apple.  The dataset withholds its test
annotations, so only train and val are packed; train supplies support images
and val is the query split.

    python scripts/build_phenobench_h5.py --out data/phenobench_544.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
from odfund import paths
import numpy as np
from PIL import Image

TARGET_SEMANTICS = (1, 3)   # crop and partial-crop; weed (2, 4) is background


def instance_boxes(instances: np.ndarray, semantics: np.ndarray,
                   visibility: np.ndarray, min_pixels: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """-> normalised cxcywh boxes for crop instances, and their visibility."""
    height, width = instances.shape
    boxes, visibilities = [], []
    for instance_id in np.unique(instances):
        if instance_id == 0:
            continue
        mask = instances == instance_id
        if mask.sum() < min_pixels:
            continue
        # An instance mask carries no class of its own; the semantic map does.
        # Majority vote rather than any-pixel, so a crop clipped by a weed is
        # still a crop.
        labels, counts = np.unique(semantics[mask], return_counts=True)
        if labels[np.argmax(counts)] not in TARGET_SEMANTICS:
            continue
        rows, cols = np.nonzero(mask)
        x0, x1 = cols.min(), cols.max() + 1
        y0, y1 = rows.min(), rows.max() + 1
        boxes.append([(x0 + x1) / 2 / width, (y0 + y1) / 2 / height,
                      (x1 - x0) / width, (y1 - y0) / height])
        visibilities.append(float(visibility[mask].mean()) / 255.0)
    return (np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(visibilities, dtype=np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=paths.path("data_dir") / "PhenoBench")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=544)
    parser.add_argument("--depth-name", default="depth_da3")
    parser.add_argument("--depth-model", default="depth-anything/DA3MONO-LARGE")
    parser.add_argument("--min-pixels", type=int, default=64,
                        help="drop instances smaller than this at source "
                             "resolution; they cannot survive the 32x32 grid")
    parser.add_argument("--invert-depth", action="store_true",
                        help="store 255-d so brighter means nearer, matching "
                             "the pineapple and apple conventions")
    args = parser.parse_args()

    records = []
    for split in ("train", "val"):
        for image_path in sorted((args.root / split / "images").glob("*.png")):
            records.append((split, image_path))
    if not records:
        raise SystemExit(f"no images under {args.root}")
    n = len(records)
    size = args.size
    print(f"{n} annotated images -> {args.out}", flush=True)

    # The plot id in the filename groups images taken over one field plot and
    # is the unit that must not be split across a support draw.
    plots = sorted({p.stem.split("_")[-1] for _, p in records})
    plot_index = {plot: i for i, plot in enumerate(plots)}
    print(f"{len(plots)} plots -> support draws are capped at {len(plots)} shots",
          flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    box_rows, box_start, box_count, box_vis = [], [], [], []
    with h5py.File(args.out, "w") as h5:
        rgb_set = h5.create_dataset("rgb", (n, size, size, 3), dtype=np.uint8,
                                    chunks=(1, size, size, 3), compression="lzf")
        depth_set = h5.create_dataset("depth", (n, size, size), dtype=np.uint8,
                                      chunks=(1, size, size), compression="lzf")
        sem_set = h5.create_dataset("semantics", (n, size, size), dtype=np.uint8,
                                    chunks=(1, size, size), compression="lzf")
        inst_set = h5.create_dataset("plant_instances", (n, size, size),
                                     dtype=np.uint16, chunks=(1, size, size),
                                     compression="lzf")
        thumb_set = h5.create_dataset("thumb", (n, 64, 64), dtype=np.uint8)
        depth_lo = h5.create_dataset("depth_percentile_01", (n,), dtype=np.float32)
        depth_hi = h5.create_dataset("depth_percentile_99", (n,), dtype=np.float32)

        for row, (split, image_path) in enumerate(records):
            name = image_path.name
            base = args.root / split
            rgb = Image.open(image_path).convert("RGB")
            source_w, source_h = rgb.size
            rgb_set[row] = np.asarray(rgb.resize((size, size), Image.LANCZOS))
            thumb_set[row] = np.asarray(
                rgb.convert("L").resize((64, 64), Image.LANCZOS))

            semantics = np.asarray(Image.open(base / "semantics" / name))
            instances = np.asarray(Image.open(base / "plant_instances" / name))
            visibility = np.asarray(Image.open(base / "plant_visibility" / name))

            # Boxes come from the full-resolution masks; only the stored copies
            # are downsampled, so no instance is lost to resampling.
            boxes, visibilities = instance_boxes(
                instances, semantics, visibility, args.min_pixels)
            box_start.append(len(box_rows))
            box_count.append(len(boxes))
            box_rows.extend(boxes.tolist())
            box_vis.extend(visibilities.tolist())

            nearest = lambda a, dtype: np.asarray(Image.fromarray(a).resize(
                (size, size), Image.NEAREST), dtype=dtype)
            sem_set[row] = nearest(semantics.astype(np.uint8), np.uint8)
            inst_set[row] = nearest(instances.astype(np.uint16), np.uint16)

            depth_path = base / args.depth_name / name
            depth16 = np.asarray(Image.open(depth_path)).astype(np.float32)
            depth16 = np.asarray(Image.fromarray(depth16).resize(
                (size, size), Image.BILINEAR))
            depth_lo[row], depth_hi[row] = float(depth16.min()), float(depth16.max())
            depth8 = np.clip(depth16 / 257.0, 0, 255).astype(np.uint8)
            depth_set[row] = (255 - depth8) if args.invert_depth else depth8

            if row % 200 == 0 or row == n - 1:
                print(f"  {row + 1}/{n}", flush=True)

        h5.create_dataset("image_id", data=np.asarray(
            [p.stem for _, p in records], dtype="S32"))
        h5.create_dataset("split", data=np.asarray(
            [s for s, _ in records], dtype="S8"))
        blocks = np.asarray([plot_index[p.stem.split("_")[-1]]
                             for _, p in records], dtype=np.int32)
        h5.create_dataset("block", data=blocks)
        h5.create_dataset("group", data=blocks)
        h5.create_dataset("has_labels", data=np.ones(n, dtype=np.bool_))
        h5.create_dataset("box_start", data=np.asarray(box_start, dtype=np.int64))
        h5.create_dataset("box_count", data=np.asarray(box_count, dtype=np.int64))
        h5.create_dataset("boxes", data=np.asarray(box_rows, dtype=np.float32
                                                   ).reshape(-1, 4))
        h5.create_dataset("box_visibility",
                          data=np.asarray(box_vis, dtype=np.float32))
        h5.create_dataset("box_class",
                          data=np.zeros(len(box_rows), dtype=np.uint8))
        h5.attrs.update({
            "dataset": "PhenoBench v1.1.0",
            "source_url": "https://www.phenobench.org",
            "license": "CC BY-NC-SA 4.0",
            "target_class": "crop (semantics 1 and 3); weed is background",
            "box_format": "normalised cxcywh from plant_instances masks",
            "box_source": "per-instance mask bounds at 1024x1024, then normalised",
            "resolution": f"{size}x{size}",
            "source_resolution": f"{source_w}x{source_h}",
            "rgb_resize": f"PIL LANCZOS {source_w} to {size}",
            "mask_resize": f"PIL NEAREST {source_w} to {size}",
            "depth_source": f"Depth Anything 3 ({args.depth_model})",
            "depth_semantics": ("relative depth, per-image 1st/99th percentile "
                                "clipping, uint8 0-255"
                                + (", brighter=nearer" if args.invert_depth
                                   else ", brighter=farther")),
            "split_policy": "official PhenoBench train/val; test labels withheld",
            "block_policy": "field plot id from the filename",
            "n_plots": len(plots),
            "min_instance_pixels": args.min_pixels,
        })
    print(f"wrote {args.out}: {n} images, {len(box_rows)} crop boxes, "
          f"{len(plots)} plots", flush=True)


if __name__ == "__main__":
    main()
