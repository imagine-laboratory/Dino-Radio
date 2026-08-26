"""Estimate a depth map for every annotated PhenoBench image with Depth Anything 3.

PhenoBench ships RGB only.  The detector's depth and RGB+D conditions need a
depth channel, so we predict one per image and cache it as a 16-bit PNG next to
the dataset.  Run this with the `da3` environment's interpreter, which is the
only one that has the model installed:

    /home/tico/anaconda3/envs/da3/bin/python scripts/phenobench_depth.py

Existing outputs are skipped, so the command resumes after an interruption.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("/media/tico/BACKUP-DIDI1/PhenoBench"))
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--model", default="depth-anything/DA3MONO-LARGE")
    parser.add_argument("--out-name", default="depth_da3")
    # DA3 is an any-view model: passing several images to one `inference` call
    # reconstructs them as views of a single scene, and a field image's depth
    # then depends on which unrelated images happened to share its batch.
    # Measured on two PhenoBench frames, the same image differs by up to 0.0055
    # between a solo and a paired call, so monocular prediction must be one at
    # a time.
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()

    import torch
    from depth_anything_3.api import DepthAnything3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loading {args.model} on {device}", flush=True)
    model = DepthAnything3.from_pretrained(args.model).to(device=device).eval()

    for split in args.splits:
        images = sorted((args.root / split / "images").glob("*.png"))
        out_dir = args.root / split / args.out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [p for p in images if not (out_dir / p.name).exists()]
        print(f"{split}: {len(images)} images, {len(todo)} to predict", flush=True)

        started = time.time()
        for index in range(0, len(todo), args.batch):
            chunk = todo[index:index + args.batch]
            with torch.no_grad():
                prediction = model.inference([str(p) for p in chunk])
            depth = np.asarray(prediction.depth, dtype=np.float32)
            if depth.ndim == 2:
                depth = depth[None]
            for path, single in zip(chunk, depth):
                # 16-bit keeps the relative depth resolution that a later uint8
                # percentile normalisation would otherwise throw away twice.
                finite = np.isfinite(single)
                if not finite.any():
                    raise RuntimeError(f"no finite depth for {path.name}")
                lo, hi = np.percentile(single[finite], [1, 99])
                scaled = np.clip((single - lo) / max(hi - lo, 1e-9), 0, 1)
                scaled[~finite] = 0.0
                Image.fromarray((scaled * 65535).astype(np.uint16)).save(
                    out_dir / path.name)
            done = min(index + args.batch, len(todo))
            if done % (args.batch * 10) == 0 or done == len(todo):
                rate = done / max(time.time() - started, 1e-9)
                print(f"  {done}/{len(todo)}  {rate:.1f} img/s  "
                      f"eta {(len(todo) - done) / max(rate, 1e-9) / 60:.1f} min",
                      flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
