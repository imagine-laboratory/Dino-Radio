"""Label support patches from SAM segmentation masks instead of box rectangles.

The detector's positive examples currently come from a rectangle inside each
annotated box -- either one fixed radius or the fixed 25/50/100%-area ladder in
`pyramid_prototype`. A rectangle is a crude stand-in for the object: this
dataset's boxes are heterogeneous (crown-only, crown+body, body-only) and a
crown is not rectangular, so every rectangle mixes some leaf into the positive
set no matter how it is sized.

This script replaces the rectangle with an actual instance mask. Each annotated
box is fed to SAM (ViT-H) as a box prompt, which returns a per-object mask; a
patch is positive when enough of its area falls inside a mask, ignored when it
touches a mask without meeting that bar, and background when it is clear of
every mask by a margin. The result is the same (grid, grid) label map the rest
of the pipeline already consumes, so nothing downstream changes.

Masks are computed once for all annotated training frames and cached as int8
label maps (a few MB), because the support draws revisit the same frames across
seeds and shot counts.

    python scripts/sam_patch_labels.py                     # build the cache
    python scripts/sam_patch_labels.py --preview 3         # + a sanity figure
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SAM_CKPT = Path("/home/tico/Desktop/research/RADIO-Det/pretrained_weights/"
                "sam_vit_h_4b8939.pth")


def boxes_to_xyxy(boxes: np.ndarray, size: int) -> np.ndarray:
    """(cx, cy, w, h) normalised -> (x0, y0, x1, y1) in pixels."""
    return np.stack([(boxes[:, 0] - boxes[:, 2] / 2) * size,
                     (boxes[:, 1] - boxes[:, 3] / 2) * size,
                     (boxes[:, 0] + boxes[:, 2] / 2) * size,
                     (boxes[:, 1] + boxes[:, 3] / 2) * size], 1)


def masks_to_labels(masks: np.ndarray, grid: int, pos_frac: float = 0.5,
                    margin_frac: float = 0.05) -> np.ndarray:
    """(N, H, W) bool masks -> (grid, grid) int8 of +1 / -1 / 0.

    A patch is positive when at least `pos_frac` of its pixels lie inside some
    mask, ambiguous when it overlaps a mask at all but falls short of that, and
    background otherwise. The ambiguous band is the mask analogue of the box
    version's ignored ring: patches straddling the object boundary are neither
    clean crown nor clean canopy, and averaging them into either prototype
    blunts the margin the score depends on.
    """
    lab = np.zeros((grid, grid), np.int8)
    if len(masks) == 0:
        return lab
    H = masks.shape[1]
    cell = H / grid
    # mean mask occupancy per patch, via a grid-shaped reduction
    any_mask = masks.any(0).astype(np.float32)
    k = int(round(cell))
    trimmed = any_mask[:grid * k, :grid * k]
    occ = trimmed.reshape(grid, k, grid, k).mean((1, 3))
    lab[occ > margin_frac] = -1
    lab[occ >= pos_frac] = 1
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--size", type=int, default=544)
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--pos-frac", type=float, default=0.5)
    ap.add_argument("--margin-frac", type=float, default=0.05)
    ap.add_argument("--ckpt", type=Path, default=SAM_CKPT)
    ap.add_argument("--out", type=Path,
                    default=Path("data/cache/sam_patch_labels_train.npz"))
    ap.add_argument("--preview", type=int, default=0,
                    help="also write a sanity figure with this many examples")
    args = ap.parse_args()

    from segment_anything import SamPredictor, sam_model_registry
    from src.data.pineapple import PineappleH5

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_h"](checkpoint=str(args.ckpt)).to(dev).eval()
    predictor = SamPredictor(sam)

    ds = PineappleH5(args.h5, args.split, size=args.size, augment=False,
                     render_box_targets=False)
    rows = [i for i in range(len(ds)) if ds._has_labels[ds.indices[i]]]
    print(f"{len(rows)} annotated {args.split} frames -> SAM ViT-H box prompts")

    labels = np.zeros((len(rows), args.grid, args.grid), np.int8)
    cover, conf, t0 = [], [], time.time()
    keep = []
    for j, r in enumerate(rows):
        it = ds[r]
        img = ((it["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5)
        img = img.clip(0, 255).astype(np.uint8)
        boxes = np.asarray(it["boxes"])
        if len(boxes) == 0:
            continue
        xyxy = boxes_to_xyxy(boxes, args.size)
        predictor.set_image(img)
        tb = predictor.transform.apply_boxes_torch(
            torch.as_tensor(xyxy, dtype=torch.float, device=dev), img.shape[:2])
        with torch.no_grad():
            m, sc, _ = predictor.predict_torch(point_coords=None, point_labels=None,
                                               boxes=tb, multimask_output=False)
        m = m[:, 0].cpu().numpy()
        labels[j] = masks_to_labels(m, args.grid, args.pos_frac, args.margin_frac)
        area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        cover += (m.sum((1, 2)) / np.maximum(area, 1)).tolist()
        conf += sc[:, 0].cpu().numpy().tolist()
        if args.preview and len(keep) < args.preview:
            keep.append((img, m, labels[j].copy()))
        if j % 100 == 0:
            el = time.time() - t0
            print(f"  {j}/{len(rows)}  [{el:.0f}s, eta {el/(j+1)*(len(rows)-j):.0f}s]",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, labels=labels, rows=np.array(rows),
                        pos_frac=args.pos_frac, margin_frac=args.margin_frac)
    print(f"\nSAM mask / box area: mean {np.mean(cover):.3f}  median "
          f"{np.median(cover):.3f}")
    print(f"SAM confidence:      mean {np.mean(conf):.3f}  "
          f"below 0.5: {100*np.mean(np.array(conf) < 0.5):.1f}%")
    print(f"positive patches/img: {(labels == 1).sum(1).sum(1).mean():.1f}  "
          f"(box ladder gives ~53 / 105 / 212 at 25 / 50 / 100% area)")
    print(f"wrote {args.out}")

    if keep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(keep), 3, figsize=(9, 3.1 * len(keep)))
        axes = np.atleast_2d(axes)
        for i, (img, m, lab) in enumerate(keep):
            axes[i, 0].imshow(img)
            axes[i, 1].imshow(img)
            axes[i, 1].imshow(m.any(0), alpha=0.45, cmap="spring")
            axes[i, 2].imshow(lab, cmap="coolwarm", vmin=-1, vmax=1,
                              interpolation="nearest")
            for a, t in zip(axes[i], ("frame", "SAM masks", "patch labels")):
                a.set_xticks([]); a.set_yticks([])
                if i == 0:
                    a.set_title(t, fontsize=10)
        fig.tight_layout()
        p = Path("reports/figures/sam_patch_labels_preview.png")
        fig.savefig(p, dpi=140, bbox_inches="tight")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
