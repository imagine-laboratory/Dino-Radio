"""Look at what the prototype scorer's false positives actually are.

The label-efficiency sweep saturates at ~0.75 F1 with precision ~0.65, and the
interpretation hinges entirely on what those false positives are:

  * if they are leaves and shadows, 0.65 is the method's real precision ceiling;
  * if they are pineapples the annotators skipped, the measured precision is a
    lower bound and the method is better than the number says.

Nothing but looking at them settles it. Green = annotated box, red dot =
predicted peak matched to a box, yellow dot = predicted peak counted as a false
positive.

Usage
-----
    python scripts/viz_probe.py --h5 data/pineapple_960x544.h5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_labels import depth_prominence, patch_labels, peaks  # noqa: E402
from src.data.pineapple import PineappleH5  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/cache/dinov2_448.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/probe_qualitative.png"))
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--quantile", type=float, default=0.93)
    args = ap.parse_args()

    blob = torch.load(args.cache, weights_only=False)
    ftr, btr, fva, bva, grid = (blob["ftr"], blob["btr"], blob["fva"],
                                blob["bva"], blob["grid"])

    # proto-margin built from every annotated training frame
    ltr = np.stack([patch_labels(b, grid) for b in btr])
    fs = F.normalize(ftr.float(), dim=-1).flatten(0, 2).numpy()
    ls = ltr.ravel()
    pp = fs[ls == 1].mean(0)
    pn = fs[ls == 0].mean(0)
    proto = pp / np.linalg.norm(pp) - pn / np.linalg.norm(pn)

    Xva = F.normalize(fva.float(), dim=-1).flatten(0, 2).numpy()
    scores = (Xva @ proto).reshape(len(fva), grid, grid)
    thr = float(np.quantile(scores, args.quantile))

    va = PineappleH5(args.h5, "val", size=544, augment=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]

    order = np.argsort([-len(b) for b in bva])[: args.rows]
    cell = 384
    sheet = Image.new("RGB", (2 * cell, len(order) * cell), "black")

    for r, k in enumerate(order):
        s = va[va_rows[k]]
        img = Image.fromarray(
            ((s["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
        ).resize((cell, cell))

        heat = torch.from_numpy(scores[k])[None, None]
        heat = F.interpolate(heat, cell, mode="bilinear", align_corners=False)[0, 0].numpy()
        lo, hi = heat.min(), heat.max()
        hm = ((heat - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8)
        heat_img = Image.fromarray(np.stack([hm, hm // 3, np.zeros_like(hm)], -1))

        gt = bva[k]
        pred = peaks(scores[k], min_dist=4, threshold=thr)

        d = ImageDraw.Draw(img)
        for cx, cy, w, h in gt:
            d.rectangle([(cx - w / 2) * cell, (cy - h / 2) * cell,
                         (cx + w / 2) * cell, (cy + h / 2) * cell], outline="lime", width=3)
        used = np.zeros(len(gt), bool)
        for px, py in pred:
            inside = np.nonzero(
                (np.abs(px - gt[:, 0]) <= gt[:, 2] / 2)
                & (np.abs(py - gt[:, 1]) <= gt[:, 3] / 2) & ~used
            )[0] if len(gt) else []
            colour = "red"
            if len(inside):
                used[inside[0]] = True
            else:
                colour = "yellow"
            x, y = px * cell, py * cell
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=colour, outline="black", width=2)

        sheet.paste(img, (0, r * cell))
        sheet.paste(heat_img, (cell, r * cell))
        print(f"row {r}: {len(gt)} annotated, {len(pred)} predicted, "
              f"{int(used.sum())} matched, {len(pred) - int(used.sum())} unmatched")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"\nwrote {args.out}  (left: green=annotated, red=matched, yellow=unmatched; "
          f"right: similarity map)")


if __name__ == "__main__":
    main()
