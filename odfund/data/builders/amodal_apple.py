"""Pack AmodalAppleSize Fuji RGB-D crops into the project's HDF5 format.

The official archive contains 1300x1300 RGB PNGs, aligned metric-depth NPY
arrays, and paired visible (modal) / completed (amodal) polygons.  This builder
resizes both modalities to 544x544, uses amodal boxes as the detector target,
and stores modal boxes plus polygon visibility for later occlusion analysis.

Depth is converted to an image-like representation independently per frame:
finite positive values are clipped to the 1st/99th percentiles, mapped to
uint8, and inverted so nearer geometry is brighter.  Invalid pixels are zero.
No annotation enters this conversion.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


SPLITS = ("train", "val", "test")
OUT_SIZE = 544


def _regions(value: dict) -> list[dict]:
    regions = value.get("regions", {})
    return list(regions.values()) if isinstance(regions, dict) else list(regions)


def _polygon(region: dict) -> tuple[np.ndarray, np.ndarray, str]:
    shape = region["shape_attributes"]
    if shape.get("name") != "polygon":
        raise ValueError(f"unsupported VIA shape {shape.get('name')!r}")
    x = np.asarray(shape["all_points_x"], dtype=np.float64)
    y = np.asarray(shape["all_points_y"], dtype=np.float64)
    if len(x) < 3 or len(x) != len(y):
        raise ValueError("invalid polygon")
    apple_id = str(region.get("region_attributes", {}).get("apple_ID", ""))
    if not apple_id:
        raise ValueError("region has no apple_ID")
    return x, y, apple_id


def _polygon_area(x: np.ndarray, y: np.ndarray) -> float:
    return float(abs(np.dot(x, np.roll(y, 1)) -
                     np.dot(y, np.roll(x, 1))) * 0.5)


def _box(x: np.ndarray, y: np.ndarray, width: int, height: int,
         crop: tuple[int, int, int, int] | None = None,
         require_center: bool = False) -> np.ndarray | None:
    x1, x2 = np.clip([x.min(), x.max()], 0, width)
    y1, y2 = np.clip([y.min(), y.max()], 0, height)
    if crop is not None:
        crop_x1, crop_y1, crop_x2, crop_y2 = crop
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if require_center and not (
                crop_x1 <= cx < crop_x2 and crop_y1 <= cy < crop_y2):
            return None
        x1, x2 = np.clip([x1, x2], crop_x1, crop_x2) - crop_x1
        y1, y2 = np.clip([y1, y2], crop_y1, crop_y2) - crop_y1
        width, height = crop_x2 - crop_x1, crop_y2 - crop_y1
        if not (x2 > x1 and y2 > y1):
            return None
    return np.asarray(((x1 + x2) / (2 * width),
                       (y1 + y2) / (2 * height),
                       max(x2 - x1, 1.0) / width,
                       max(y2 - y1, 1.0) / height), dtype=np.float32)


def _read_via(path: Path) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    raw = json.loads(path.read_text())
    images = {}
    for value in raw.values():
        by_id = {}
        for region in _regions(value):
            x, y, apple_id = _polygon(region)
            if apple_id in by_id:
                raise ValueError(f"{value['filename']}: duplicate apple {apple_id}")
            by_id[apple_id] = (x, y)
        images[value["filename"]] = by_id
    return images


def _capture_id(filename: str) -> str:
    match = re.match(r"(.+)_\d+\.png$", filename)
    if not match:
        raise ValueError(f"cannot derive source capture from {filename}")
    return match.group(1)


def _load_pair(task: tuple[str, str, str,
                           tuple[int, int, int, int] | None]) -> tuple:
    image_path_s, depth_path_s, filename, crop = task
    image_path, depth_path = Path(image_path_s), Path(depth_path_s)
    with Image.open(image_path) as handle:
        rgb_source = handle.convert("RGB")
        source_size = rgb_source.size
        if crop is not None:
            rgb_source = rgb_source.crop(crop)
        rgb = np.asarray(rgb_source.resize(
            (OUT_SIZE, OUT_SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)

    depth = np.load(depth_path, allow_pickle=False)
    if depth.ndim != 2 or depth.shape != (source_size[1], source_size[0]):
        raise ValueError(
            f"{filename}: RGB {source_size}, depth {depth.shape}")
    valid = np.isfinite(depth) & (depth > 0)
    valid_fraction = float(valid.mean())
    if not valid.any():
        depth_u8 = np.zeros(depth.shape, dtype=np.uint8)
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(depth[valid], (1.0, 99.0)).astype(float)
        if not hi > lo:
            hi = lo + 1.0
        scaled = (hi - np.clip(depth, lo, hi)) / (hi - lo)
        scaled[~valid] = 0.0
        depth_u8 = np.rint(scaled * 255).astype(np.uint8)
    depth_image = Image.fromarray(depth_u8, mode="L")
    if crop is not None:
        depth_image = depth_image.crop(crop)
        crop_x1, crop_y1, crop_x2, crop_y2 = crop
        valid_fraction = float(
            valid[crop_y1:crop_y2, crop_x1:crop_x2].mean())
    depth_small = np.asarray(depth_image.resize(
        (OUT_SIZE, OUT_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    thumb = np.asarray(Image.fromarray(rgb, mode="RGB").convert("L").resize(
        (64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
    return filename, rgb, depth_small, thumb, valid_fraction, lo, hi, source_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="extracted 02-annotated_data_fuji directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0,
                        help="debug only: retain this many images per split")
    parser.add_argument(
        "--content-crop", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
        help=("crop every RGB/depth image in source pixels before resizing; "
              "amodal boxes whose centres fall outside are removed and "
              "crossing boxes are clipped to the crop"))
    args = parser.parse_args()
    root, output = args.root.resolve(), args.out.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")

    crop = tuple(args.content_crop) if args.content_crop is not None else None
    if crop is not None:
        crop_x1, crop_y1, crop_x2, crop_y2 = crop
        if not (0 <= crop_x1 < crop_x2 <= 1300 and
                0 <= crop_y1 < crop_y2 <= 1300):
            raise SystemExit(f"invalid --content-crop {crop}")
        if crop_x2 - crop_x1 != crop_y2 - crop_y1:
            raise SystemExit("--content-crop must be square")

    records = []
    for split in SPLITS:
        modal = _read_via(
            root / "gt_json" / split / "via_region_data_modal.json")
        amodal = _read_via(
            root / "gt_json" / split / "via_region_data_amodal.json")
        if set(modal) != set(amodal):
            raise RuntimeError(f"{split}: modal/amodal image mismatch")
        filenames = sorted(modal)
        if args.limit:
            filenames = filenames[:args.limit]
        for filename in filenames:
            if set(modal[filename]) != set(amodal[filename]):
                raise RuntimeError(f"{filename}: modal/amodal apple-ID mismatch")
            records.append((split, filename, modal[filename], amodal[filename]))

    image_size = None
    box_rows, modal_box_rows, visibility_rows, apple_ids = [], [], [], []
    box_start = np.zeros(len(records), dtype=np.int64)
    box_count = np.zeros(len(records), dtype=np.int64)
    for index, (_split, filename, modal, amodal) in enumerate(records):
        # Official annotated crops are square 1300x1300.  Coordinates are
        # checked against the actual file below before any pixels are written.
        width = height = 1300
        box_start[index] = len(box_rows)
        for apple_id in sorted(amodal):
            mx, my = modal[apple_id]
            ax, ay = amodal[apple_id]
            amodal_box = _box(ax, ay, width, height, crop,
                              require_center=crop is not None)
            if amodal_box is None:
                continue
            modal_box = _box(mx, my, width, height, crop,
                             require_center=False)
            if modal_box is None:
                raise RuntimeError(
                    f"{filename}: retained apple {apple_id} has no visible "
                    "modal region inside content crop")
            box_rows.append(amodal_box)
            modal_box_rows.append(modal_box)
            amodal_area = _polygon_area(ax, ay)
            visibility_rows.append(
                np.clip(_polygon_area(mx, my) / max(amodal_area, 1e-9), 0, 1))
            apple_ids.append(apple_id)
        box_count[index] = len(box_rows) - box_start[index]

    captures = sorted({_capture_id(filename) for _, filename, _, _ in records})
    capture_index = {name: index for index, name in enumerate(captures)}
    blocks = np.asarray([
        capture_index[_capture_id(filename)] for _, filename, _, _ in records
    ], dtype=np.int32)

    output.parent.mkdir(parents=True, exist_ok=True)
    tasks = []
    for split, filename, _modal, _amodal in records:
        tasks.append((str(root / "images" / split / filename),
                      str(root / "depth_maps" / f"{Path(filename).stem}.npy"),
                      filename, crop))

    started = time.time()
    with h5py.File(output, "w") as h5:
        crop_description = ("none" if crop is None else
                            f"x={crop[0]}:{crop[2]},y={crop[1]}:{crop[3]}")
        h5.attrs.update({
            "dataset": "AmodalAppleSize_RGB-D annotated Fuji subset",
            "persistent_id": "doi:10.34810/DATA916",
            "source_root": str(root),
            "source_resolution": "1300x1300",
            "resolution": f"{OUT_SIZE}x{OUT_SIZE}",
            "rgb_resize": (f"PIL crop {crop_description}, then LANCZOS to 544"),
            "depth_resize": (f"PIL crop {crop_description}, then bilinear to 544"),
            "content_crop_source_pixels": crop_description,
            "depth_semantics": (
                "aligned physical depth; per-image 1st/99th percentile clipping; "
                "uint8 0-255; brighter=nearer; invalid=0"),
            "target_boxes": (
                "amodal polygon bounds; when cropped, require amodal centre "
                "inside content window and clip bounds to that window"),
            "box_format": "normalised cxcywh",
            "split_policy": "official published train/val/test",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        n = len(records)
        d_rgb = h5.create_dataset(
            "rgb", (n, OUT_SIZE, OUT_SIZE, 3), dtype=np.uint8,
            chunks=(1, OUT_SIZE, OUT_SIZE, 3))
        d_depth = h5.create_dataset(
            "depth", (n, OUT_SIZE, OUT_SIZE), dtype=np.uint8,
            chunks=(1, OUT_SIZE, OUT_SIZE))
        d_thumb = h5.create_dataset("thumb", (n, 64, 64), dtype=np.uint8)
        valid_fraction = h5.create_dataset("depth_valid_fraction", (n,), dtype=np.float32)
        depth_lo = h5.create_dataset("depth_percentile_01", (n,), dtype=np.float32)
        depth_hi = h5.create_dataset("depth_percentile_99", (n,), dtype=np.float32)

        h5.create_dataset("image_id", data=np.asarray(
            [filename.removesuffix(".png") for _, filename, _, _ in records],
            dtype="S32"))
        h5.create_dataset("split", data=np.asarray(
            [split for split, _, _, _ in records], dtype="S5"))
        h5.create_dataset("block", data=blocks)
        h5.create_dataset("group", data=blocks)
        h5.create_dataset("has_labels", data=np.ones(n, dtype=np.bool_))
        h5.create_dataset("box_start", data=box_start)
        h5.create_dataset("box_count", data=box_count)
        h5.create_dataset("boxes", data=np.asarray(box_rows, dtype=np.float32))
        h5.create_dataset("modal_boxes", data=np.asarray(
            modal_box_rows, dtype=np.float32))
        h5.create_dataset("box_visibility", data=np.asarray(
            visibility_rows, dtype=np.float32))
        h5.create_dataset("box_class", data=np.zeros(len(box_rows), dtype=np.uint8))
        h5.create_dataset("apple_id", data=np.asarray(apple_ids, dtype="S16"))

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for done, result in enumerate(pool.map(
                    _load_pair, tasks, chunksize=4), start=1):
                filename, rgb, depth, thumb, fraction, lo, hi, source_size = result
                if source_size != (1300, 1300):
                    raise RuntimeError(f"{filename}: unexpected source size {source_size}")
                index = done - 1
                if filename != records[index][1]:
                    raise RuntimeError("worker result ordering changed")
                d_rgb[index], d_depth[index], d_thumb[index] = rgb, depth, thumb
                valid_fraction[index], depth_lo[index], depth_hi[index] = fraction, lo, hi
                if done % 100 == 0 or done == n:
                    rate = done / (time.time() - started)
                    print(f"{done}/{n} ({rate:.1f} images/s, "
                          f"ETA {(n - done) / max(rate, 1e-9) / 60:.1f} min)",
                          flush=True)

    print(f"wrote {output} ({output.stat().st_size / 1e9:.2f} GB)")
    print(f"images={len(records)} boxes={len(box_rows)} captures={len(captures)}")


if __name__ == "__main__":
    main()
