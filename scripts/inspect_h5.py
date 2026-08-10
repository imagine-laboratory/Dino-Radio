"""Visual and numerical sanity check of the packed dataset and its splits.

Renders a montage per split: RGB with ground-truth boxes drawn, the aligned
depth crop, the rendered centre heatmap, and the boxes recovered by running
`decode_boxes` on that heatmap. The last column is the important one -- if the
render/decode round trip does not return the boxes it was given, the whole
"generate the labels as image channels" plan does not work.

Usage
-----
    python scripts/inspect_h5.py --h5 data/pineapple_960x544.h5 --out reports/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5, collate, decode_boxes  # noqa: E402


def to_pil(t: torch.Tensor) -> Image.Image:
    a = ((t.numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a[:, :, 0] if a.shape[2] == 1 else a).convert("RGB")


def draw(img: Image.Image, boxes: np.ndarray, colour: str, width: int = 2) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    for cx, cy, bw, bh in boxes:
        d.rectangle(
            [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
            outline=colour, width=width,
        )
    return img


def heat_to_pil(heat: torch.Tensor) -> Image.Image:
    a = (heat.numpy()[0] * 255).clip(0, 255).astype(np.uint8)
    rgb = np.zeros((*a.shape, 3), np.uint8)
    rgb[..., 0] = a
    rgb[..., 1] = a // 3
    return Image.fromarray(rgb)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--rows", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        ds = PineappleH5(args.h5, split, size=args.size, augment=(split == "train"))
        print(f"\n{split}: {len(ds)} frames")

        # pick annotated examples so the box columns are meaningful
        annotated = [i for i in range(len(ds)) if ds._has_labels[ds.indices[i]]]
        picks = annotated[:: max(1, len(annotated) // args.rows)][: args.rows]

        tiles, ious = [], []
        for i in picks:
            s = ds[i]
            gt = s["boxes"].numpy()
            dec, scores = decode_boxes(s["heat"].numpy(), s["size_map"].numpy())
            tiles.append([
                draw(to_pil(s["rgb"]), gt, "lime"),
                to_pil(s["depth"]),
                heat_to_pil(s["heat"]),
                draw(to_pil(s["rgb"]), dec, "red"),
            ])
            ious.append(round_trip_quality(gt, dec))
            print(f"  idx {i:5d}  gt boxes {len(gt):3d}  decoded {len(dec):3d}  "
                  f"matched@0.5 {ious[-1]['matched']}/{len(gt)}  "
                  f"mean IoU {ious[-1]['mean_iou']:.3f}")

        cell = args.size
        sheet = Image.new("RGB", (4 * cell, len(tiles) * cell), "black")
        for r, row in enumerate(tiles):
            for c, img in enumerate(row):
                sheet.paste(img.resize((cell, cell)), (c * cell, r * cell))
        path = args.out / f"sanity_{split}.png"
        sheet.save(path)
        print(f"  wrote {path}  (columns: RGB+GT | depth | heatmap | RGB+decoded)")

        m = np.mean([q["mean_iou"] for q in ious])
        print(f"  round-trip mean IoU over the sampled rows: {m:.3f}")

    # loader smoke test
    ds = PineappleH5(args.h5, "train", size=args.size)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, collate_fn=collate, num_workers=4)
    b = next(iter(dl))
    print("\nbatch shapes:")
    for k, v in b.items():
        print(f"  {k:11s} {tuple(v.shape) if torch.is_tensor(v) else f'list[{len(v)}]'}")
    print(f"  rgb range   [{b['rgb'].min():.2f}, {b['rgb'].max():.2f}]")
    print(f"  depth range [{b['depth'].min():.2f}, {b['depth'].max():.2f}]")
    print(f"  annotated in batch: {int(b['has_labels'].sum())}/8")


def round_trip_quality(gt: np.ndarray, dec: np.ndarray) -> dict:
    """Greedy IoU match of decoded boxes against ground truth."""
    if len(gt) == 0:
        return {"matched": 0, "mean_iou": 1.0 if len(dec) == 0 else 0.0}
    if len(dec) == 0:
        return {"matched": 0, "mean_iou": 0.0}

    def xyxy(b):
        return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)

    a, c = xyxy(gt), xyxy(dec)
    ix1 = np.maximum(a[:, None, 0], c[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], c[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], c[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], c[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_c = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    iou = inter / (area_a[:, None] + area_c[None, :] - inter + 1e-9)
    best = iou.max(axis=1)
    return {"matched": int((best >= 0.5).sum()), "mean_iou": float(best.mean())}


if __name__ == "__main__":
    main()
