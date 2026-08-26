"""Pack the pineapple RGB + depth + box annotations into a single HDF5 file.

Source
------
FULL_VERTICAL_PINEAPPLE.zip        4908 x 1920x1088 RGB PNG   (13.2 GB)
FULL_UNIFIED_DEPTH_BASE_V2.zip     4908 x 1920x1088 L   PNG   ( 2.2 GB)
labels_contents.csv                17613 YOLO boxes over 1996 of those images

Output
------
A single .h5 holding both modalities at exactly half resolution (960x544).
The downsample is an exact 2x box average (`PIL.Image.reduce(2)`), so it is a
clean, deterministic, aspect-preserving decimation -- no resampling kernel, no
ringing, no aspect change (1920:1088 == 960:544 == 30:17).

960x544 is chosen so the largest square crop the loader can take (544x544)
still covers the full frame height, and 544 -> 256 (the RAE input size) is a
downsample rather than an upsample. Training at 256 or 512 from this file is
pixel-identical to cropping the original 1088-tall frames and resizing.

Boxes are stored CSR-style (`box_start` / `box_count` index into `boxes`) since
each image has a different number of them.

Usage
-----
    python -m odfund.data.builders.pineapple --out data/pineapple_960x544.h5
"""

from __future__ import annotations

import argparse
import csv
import io
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
from odfund import paths
import numpy as np
from PIL import Image

# Defaults sit under paths.data_dir; override with the matching CLI flag.
RGB_ZIP = str(paths.path("data_dir") / "pineapple" / "FULL_VERTICAL_PINEAPPLE.zip")
DEPTH_ZIP = str(paths.path("data_dir") / "pineapple" / "FULL_UNIFIED_DEPTH_BASE_V2.zip")
LABELS_CSV = str(paths.path("data_dir") / "pineapple" / "labels_contents.csv")

RGB_PREFIX = "FULL_UNIFIED/"
DEPTH_PREFIX = "FULL_UNIFIED_DEPTH_BASE_V2/"

SRC_W, SRC_H = 1920, 1088
DOWN = 2
OUT_W, OUT_H = SRC_W // DOWN, SRC_H // DOWN  # 960 x 544

THUMB_W, THUMB_H = 64, 36  # used by make_splits.py to group near-duplicate frames

# A handful of rows in the CSV are zero-area copy-paste artefacts (four files
# share the exact same w=0.0 box), so anything this thin is dropped.
MIN_BOX_SIDE = 0.005


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #

_ZIPS: dict[str, zipfile.ZipFile] = {}


def _zf(path: str) -> zipfile.ZipFile:
    """One ZipFile handle per worker process (handles are not fork-safe)."""
    if path not in _ZIPS:
        _ZIPS[path] = zipfile.ZipFile(path)
    return _ZIPS[path]


def _load_one(image_id: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    rgb_png = _zf(RGB_ZIP).read(f"{RGB_PREFIX}{image_id}.png")
    depth_png = _zf(DEPTH_ZIP).read(f"{DEPTH_PREFIX}{image_id}.png")

    rgb = Image.open(io.BytesIO(rgb_png)).convert("RGB")
    depth = Image.open(io.BytesIO(depth_png)).convert("L")
    if rgb.size != (SRC_W, SRC_H) or depth.size != (SRC_W, SRC_H):
        raise ValueError(f"{image_id}: unexpected size {rgb.size} / {depth.size}")

    rgb_small = rgb.reduce(DOWN)
    depth_small = depth.reduce(DOWN)
    thumb = rgb_small.convert("L").resize((THUMB_W, THUMB_H), Image.BILINEAR)

    return (
        image_id,
        np.asarray(rgb_small, dtype=np.uint8),
        np.asarray(depth_small, dtype=np.uint8),
        np.asarray(thumb, dtype=np.uint8),
    )


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #


def read_labels(csv_path: str) -> dict[str, list[tuple[int, float, float, float, float]]]:
    """image_id -> [(cls, cx, cy, w, h), ...] in normalised xywh, YOLO order."""
    per_image: dict[str, list] = defaultdict(list)
    dropped = 0
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            w, h = float(row["w"]), float(row["h"])
            if w < MIN_BOX_SIDE or h < MIN_BOX_SIDE:
                dropped += 1
                continue
            image_id = row["filename"].removesuffix(".txt")
            per_image[image_id].append(
                (int(row["class"]), float(row["cx"]), float(row["cy"]), w, h)
            )
    print(f"  labels: {sum(len(v) for v in per_image.values())} boxes over "
          f"{len(per_image)} images ({dropped} degenerate rows dropped)")
    return per_image


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> None:
    # The zip readers reach these through module scope, so the CLI overrides
    # are bound here once rather than threaded through every call below.
    global RGB_ZIP, DEPTH_ZIP, LABELS_CSV
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rgb-zip", default=RGB_ZIP,
                    help="FULL_VERTICAL_PINEAPPLE.zip (default: under data_dir)")
    ap.add_argument("--depth-zip", default=DEPTH_ZIP,
                    help="FULL_UNIFIED_DEPTH_BASE_V2.zip (default: under data_dir)")
    ap.add_argument("--labels", default=LABELS_CSV,
                    help="labels_contents.csv (default: under data_dir)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="debug: only pack N images")
    args = ap.parse_args()
    RGB_ZIP, DEPTH_ZIP, LABELS_CSV = args.rgb_zip, args.depth_zip, args.labels

    args.out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(RGB_ZIP) as zf:
        rgb_ids = {n[len(RGB_PREFIX):-4] for n in zf.namelist() if n.endswith(".png")}
    with zipfile.ZipFile(DEPTH_ZIP) as zf:
        depth_ids = {n[len(DEPTH_PREFIX):-4] for n in zf.namelist() if n.endswith(".png")}

    missing = rgb_ids ^ depth_ids
    if missing:
        raise SystemExit(f"RGB/depth id mismatch on {len(missing)} ids, e.g. {list(missing)[:5]}")

    image_ids = sorted(rgb_ids)
    if args.limit:
        image_ids = image_ids[: args.limit]
    n = len(image_ids)
    print(f"packing {n} paired images at {OUT_W}x{OUT_H}")

    labels = read_labels(LABELS_CSV)
    unknown = set(labels) - rgb_ids
    if unknown:
        raise SystemExit(f"{len(unknown)} labelled ids have no image, e.g. {list(unknown)[:5]}")

    # Flatten boxes into one CSR-style array up front; order follows image_ids.
    box_rows, box_start, box_count = [], np.zeros(n, np.int64), np.zeros(n, np.int64)
    for i, image_id in enumerate(image_ids):
        rows = labels.get(image_id, [])
        box_start[i] = len(box_rows)
        box_count[i] = len(rows)
        box_rows.extend(rows)
    boxes_arr = np.asarray(box_rows, dtype=np.float64) if box_rows else np.zeros((0, 5))
    # NB: "no boxes" here means "never annotated", not "verified empty" -- only
    # 1996 of the 4908 frames were passed through annotation at all.
    has_labels = box_count > 0

    with h5py.File(args.out, "w") as h5:
        h5.attrs["source_rgb_zip"] = RGB_ZIP
        h5.attrs["source_depth_zip"] = DEPTH_ZIP
        h5.attrs["source_labels_csv"] = LABELS_CSV
        h5.attrs["source_resolution"] = f"{SRC_W}x{SRC_H}"
        h5.attrs["resolution"] = f"{OUT_W}x{OUT_H}"
        h5.attrs["downsample"] = f"exact {DOWN}x box average (PIL reduce)"
        h5.attrs["depth_semantics"] = (
            "monocular relative depth, per-image normalised to uint8 0-255, "
            "brighter = nearer. NOT metric and NOT comparable across images."
        )
        h5.attrs["box_format"] = "normalised cxcywh (YOLO), relative to the full frame"
        h5.attrs["created"] = time.strftime("%Y-%m-%d %H:%M:%S")

        d_rgb = h5.create_dataset(
            "rgb", (n, OUT_H, OUT_W, 3), dtype=np.uint8, chunks=(1, OUT_H, OUT_W, 3)
        )
        d_depth = h5.create_dataset(
            "depth", (n, OUT_H, OUT_W), dtype=np.uint8, chunks=(1, OUT_H, OUT_W)
        )
        d_thumb = h5.create_dataset("thumb", (n, THUMB_H, THUMB_W), dtype=np.uint8)

        h5.create_dataset("image_id", data=np.array(image_ids, dtype="S32"))
        h5.create_dataset("has_labels", data=has_labels)
        h5.create_dataset("box_start", data=box_start)
        h5.create_dataset("box_count", data=box_count)
        h5.create_dataset("boxes", data=boxes_arr[:, 1:].astype(np.float32))
        h5.create_dataset("box_class", data=boxes_arr[:, 0].astype(np.uint8))

        index = {image_id: i for i, image_id in enumerate(image_ids)}
        t0, done = time.time(), 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for image_id, rgb, depth, thumb in pool.map(_load_one, image_ids, chunksize=8):
                i = index[image_id]
                d_rgb[i] = rgb
                d_depth[i] = depth
                d_thumb[i] = thumb
                done += 1
                if done % 250 == 0 or done == n:
                    rate = done / (time.time() - t0)
                    print(f"  {done}/{n}  {rate:.1f} img/s  "
                          f"eta {(n - done) / rate / 60:.1f} min", flush=True)

    size_gb = args.out.stat().st_size / 1e9
    print(f"\nwrote {args.out}  ({size_gb:.2f} GB)")
    print(f"  {n} images, {int(has_labels.sum())} labelled, {len(boxes_arr)} boxes")
    print("  next: python -m odfund.data.builders.splits --h5", args.out)


if __name__ == "__main__":
    main()
