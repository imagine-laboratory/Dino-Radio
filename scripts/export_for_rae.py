"""Export a split from the HDF5 as an ImageFolder that RAE's scripts can read.

RAE's `src/stage1_sample_ddp.py` loads through `torchvision.datasets.ImageFolder`
and applies its own `center_crop_arr`. Writing frames that are *already* the
target size makes that transform a no-op, so the pixels the pretrained model
sees are byte-identical to what `PineappleH5` will feed our own fine-tuning
runs. That is the whole point: the only difference between our setup and RAE's
is then the dataset, not the preprocessing.

The crop comes from `PineappleH5` itself (deterministic centre crop at
`augment=False`) rather than being reimplemented here, so the two cannot drift.

Modes
-----
rgb      the RGB frame
depth    the depth map replicated to 3 channels, to ask how well a frozen
         ImageNet/DINOv2 prior reconstructs depth-as-an-image with no
         fine-tuning at all -- the zero-capacity end of the Arm 0 question

Usage
-----
    python scripts/export_for_rae.py --h5 data/pineapple_960x544.h5 \
        --split test --mode rgb   --out exports/test_rgb
    python scripts/export_for_rae.py --h5 data/pineapple_960x544.h5 \
        --split test --mode depth --out exports/test_depth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5  # noqa: E402


def to_uint8(x: np.ndarray) -> np.ndarray:
    """(C, H, W) in [-1, 1] -> (H, W, 3) uint8, replicating a single channel."""
    a = ((x.transpose(1, 2, 0) + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
    return np.repeat(a, 3, axis=2) if a.shape[2] == 1 else a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--mode", default="rgb", choices=("rgb", "depth"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # ImageFolder insists on at least one class subdirectory
    dest = args.out / "all"
    dest.mkdir(parents=True, exist_ok=True)

    ds = PineappleH5(
        args.h5, args.split, size=args.size, augment=False, render_box_targets=False
    )
    ids = [s.decode() if isinstance(s, bytes) else s for s in ds.h5["image_id"][:]]

    for i in range(len(ds)):
        s = ds[i]
        img = to_uint8(s[args.mode].numpy())
        Image.fromarray(img).save(dest / f"{ids[int(s['index'])]}.png", optimize=False)
        if (i + 1) % 100 == 0 or i + 1 == len(ds):
            print(f"  {i + 1}/{len(ds)}", flush=True)

    n = len(list(dest.glob("*.png")))
    mb = sum(p.stat().st_size for p in dest.glob("*.png")) / 1e6
    print(f"\nwrote {n} PNGs at {args.size}x{args.size} to {dest}  ({mb:.0f} MB)")
    print("point RAE at the parent directory:")
    print(f"  --data-path {args.out} --image-size {args.size}")


if __name__ == "__main__":
    main()
