"""Rewrite an existing dataset HDF5 with Depth Anything 3 depth in place of its
stored depth channel.

The AmodalAppleSize sensor depth is only 64% valid on average and is noisier
than the RGB it accompanies, which caps every depth and RGB+D result on that
benchmark.  This produces a sibling file with a predicted depth channel so the
two can be compared on identical images, boxes and splits -- only the depth
differs.

Run with the `da3` environment's interpreter:

    /home/tico/anaconda3/envs/da3/bin/python scripts/rebuild_depth_da3.py \
        --src  /path/amodal_apple_content_544.h5 \
        --dst  /path/amodal_apple_content_544_da3.h5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--model", default="depth-anything/DA3MONO-LARGE")
    parser.add_argument("--chunk", type=int, default=64,
                        help="rows copied per read; inference is always one "
                             "image at a time")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from depth_anything_3.api import DepthAnything3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loading {args.model} on {device}", flush=True)
    model = DepthAnything3.from_pretrained(args.model).to(device=device).eval()

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.src, "r") as src, h5py.File(args.dst, "w") as dst:
        n, height, width = src["depth"].shape
        for key in src:
            if key == "depth":
                continue
            src.copy(key, dst)          # boxes, splits and masks pass through
        for key, value in src.attrs.items():
            dst.attrs[key] = value

        depth_set = dst.create_dataset("depth", (n, height, width),
                                       dtype=np.uint8,
                                       chunks=(1, height, width),
                                       compression="lzf")
        started = time.time()
        for start in range(0, n, args.chunk):
            stop = min(start + args.chunk, n)
            rgb_chunk = src["rgb"][start:stop]
            for offset, rgb in enumerate(rgb_chunk):
                # One image per call: DA3 is an any-view model and a multi-image
                # call reconstructs them as one scene, making each prediction
                # depend on its batch mates.
                with torch.no_grad():
                    prediction = model.inference([np.ascontiguousarray(rgb)])
                depth = np.asarray(prediction.depth, dtype=np.float32)
                if depth.ndim == 3:
                    depth = depth[0]
                finite = np.isfinite(depth)
                lo, hi = np.percentile(depth[finite], [1, 99])
                scaled = np.clip((depth - lo) / max(hi - lo, 1e-9), 0, 1)
                scaled[~finite] = 1.0
                if scaled.shape != (height, width):
                    scaled = np.asarray(Image.fromarray(scaled).resize(
                        (width, height), Image.BILINEAR))
                # DA3 returns larger values for farther surfaces; the datasets
                # in this project store brighter = nearer.
                depth_set[start + offset] = (
                    255 - np.clip(scaled * 255, 0, 255)).astype(np.uint8)
            done = stop
            rate = done / max(time.time() - started, 1e-9)
            print(f"  {done}/{n}  {rate:.1f} img/s  "
                  f"eta {(n - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)

        dst.attrs["depth_source"] = f"Depth Anything 3 ({args.model})"
        dst.attrs["depth_semantics"] = (
            "predicted relative depth, per-image 1st/99th percentile clipping, "
            "uint8 0-255, brighter=nearer, no invalid pixels")
        dst.attrs["depth_replaces"] = str(args.src)
    print(f"wrote {args.dst}", flush=True)


if __name__ == "__main__":
    main()
