"""The score map as 3-D terrain over the image: why AUC and detection disagree.

The detector turns each image into a 32x32 grid of scores and then keeps only
patches that are higher than all eight of their neighbours. That makes the
score map a landscape and the detector a summit-finder. AUC, by contrast,
compares the *height* of every patch and never asks whether a patch is a summit.

This renders that landscape for two readout spaces with **identical patch-level
AUC (0.882 each)** but the best and worst detection F1 in the study:

    RADIO SigLIP head   F1 0.776   -- few, clean summits
    RADIO SAM head      F1 0.616   -- lumpy plains, many false summits

Height is plotted as `score - threshold`, so the flat translucent plane at z=0
is the detection threshold: anything poking through it is a detection
candidate. That makes the two spaces directly comparable despite their scores
living on different scales.

Images are not hand-picked for effect -- every validation frame is scored in
both spaces and ranked by how much worse SAM's false-positive count is, so the
frames shown are the ones where the difference is real and largest. The chosen
frames and their counts are written to the JSON alongside.

    python scripts/score_landscape_3d.py
    python scripts/score_landscape_3d.py --n-img 3 --mode rgb+depth
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (area_to_core, match, patch_labels,  # noqa: E402
                                       peaks, pick_threshold, pyramid_prototype)
from scripts.proto_tsne import ensure_cache  # noqa: E402

RADIO_ROOT = Path("/home/tico/Desktop/research/RADIO-Det/RADIO")
PAIR = [
    ("siglip", "RADIO SigLIP head", "radio", "siglip",
     "data/cache/fewshot_512_radio_siglip.pt", 512, "F1 0.776"),
    ("sam", "RADIO SAM head", "radio", "sam",
     "data/cache/fewshot_512_radio_sam.pt", 512, "F1 0.616"),
]
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
# footprint colours: cyan reads as "given", lime as "predicted", and
# both stay legible over magma's purple-to-orange ramp
C_GT = "#22d3ee"                     # ground truth, everywhere
C_PRED = {"siglip": "#a3e635", "sam": "#f472b6"}   # one colour per space


def score_val(cache: Path, h5_path, mode, areas, shot, seed):
    """-> (score maps above threshold, boxes, grid, peaks per image)."""
    from src.data.pineapple import PineappleH5

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    def desc(r, d, idx=None):
        def norm(t):
            x = (t if idx is None else t[idx]).float()
            x = x.reshape(-1, x.shape[-1])
            return x / (x.norm(dim=1, keepdim=True) + 1e-9)
        if mode == "rgb":
            o = norm(r)
        elif mode == "depth":
            o = norm(d)
        else:
            o = torch.cat([norm(r), norm(d)], 1)
            o = o / (o.norm(dim=1, keepdim=True) + 1e-9)
        return o.numpy()

    rng = np.random.default_rng(seed)
    bl = rng.permutation(np.unique(tr_block))[:shot]
    pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
    lab = [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
           for a in areas]
    sup_d = desc(rtr, dtr, pick)
    proto = pyramid_prototype(sup_d, [L[pick].ravel() for L in lab])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    thr = pick_threshold(list((sup_d @ proto).reshape(len(pick), grid, grid)),
                         [btr[i] for i in pick], min_dist)
    s = (desc(rva, dva) @ proto).reshape(len(rva), grid, grid)
    pk = [peaks(s[i], min_dist, thr) for i in range(len(rva))]
    # detections are drawn at the support set's mean box size, as the pipeline does
    sup_wh = np.concatenate([btr[i][:, 2:] for i in pick if len(btr[i])])
    box_wh = sup_wh.mean(0) if len(sup_wh) else all_wh.mean(0)
    del b, rtr, dtr, rva, dva
    return s - thr, bva, grid, pk, min_dist, box_wh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--mode", default="rgb+depth")
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-img", type=int, default=2)
    ap.add_argument("--frames", type=int, nargs="+", default=None,
                    help="explicit validation frame indices; default ranks every "
                         "frame by how many more false positives SAM produces")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--elev", type=float, default=62.0)
    ap.add_argument("--azim", type=float, default=-86.0,
                    help="-90 aligns grid columns with image columns exactly; a few "
                         "degrees off restores depth cues at a small cost in alignment")
    ap.add_argument("--zaspect", type=float, default=0.75)
    ap.add_argument("--suptitle", action="store_true",
                    help="draw the figure-level title; off by default so the "
                         "explanation lives in the LaTeX caption instead")
    ap.add_argument("--out", type=Path,
                    default=Path("paper/figures/score_landscape.pdf"))
    ap.add_argument("--json", type=Path, default=Path("reports/score_landscape.json"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    got = {}
    for key, label, enc, adaptor, cache, res, f1 in PAIR:
        print(f"[{label}]", flush=True)
        cache = Path(cache)
        created = ensure_cache(enc, adaptor, cache, args.h5, res, args.batch, dev)
        got[key] = score_val(cache, args.h5, args.mode, args.areas,
                             args.shot, args.seed)
        if created and not args.keep_cache:
            cache.unlink()

    bva = got["siglip"][1]
    grid = got["siglip"][2]
    # rank frames by how much worse SAM's false-positive count is -- selection
    # is by measurement, not by eye
    stats = []
    for i in range(len(bva)):
        row = {"i": i, "n_gt": len(bva[i])}
        for k in ("siglip", "sam"):
            tp, fp, fn = match(got[k][3][i], bva[i])
            row[k] = {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                      "n_peak": int(len(got[k][3][i]))}
        row["fp_gap"] = row["sam"]["fp"] - row["siglip"]["fp"]
        stats.append(row)
    if args.frames:
        by_i = {r["i"]: r for r in stats}
        order = [by_i[i] for i in args.frames]
        print("\nchosen frames (explicit --frames):")
    else:
        order = sorted(stats, key=lambda r: (-r["fp_gap"], -r["n_gt"]))[:args.n_img]
        print("\nchosen frames (ranked by SAM false positives minus SigLIP's):")
    for r in order:
        print(f"  val#{r['i']:3d}  gt {r['n_gt']:2d} | SigLIP {r['siglip']['n_peak']:2d} "
              f"peaks ({r['siglip']['fp']} false) | SAM {r['sam']['n_peak']:2d} peaks "
              f"({r['sam']['fp']} false)")

    from src.data.pineapple import PineappleH5
    va = PineappleH5(args.h5, "val", size=544, augment=False, render_box_targets=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]

    n = len(order)
    fig = plt.figure(figsize=(9.6, 3.6 * n))
    fig.patch.set_facecolor(SURFACE)
    X, Y = np.meshgrid(np.arange(grid), np.arange(grid))
    overlays = []          # (ax, score_map, cx, cy, w, h, colour), drawn after layout
    for r_i, r in enumerate(order):
        i = r["i"]
        img = ((va[va_rows[i]]["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5)
        img = img.clip(0, 255).astype(np.uint8)

        # Left panel: the two channels the RGB+Depth descriptor is built from,
        # stacked like cards -- depth behind, RGB in front -- so the figure shows
        # what actually feeds the score map rather than only the colour image.
        depth = ((va[va_rows[i]]["depth"].numpy()[0] + 1) * 127.5)
        depth = depth.clip(0, 255).astype(np.uint8)
        ax = fig.add_subplot(n, 3, r_i * 3 + 1)
        off = 62                                   # card offset in pixels
        ax.imshow(depth, cmap="gray", extent=(off, 544 + off, -off, 544 - off),
                  zorder=1)
        ax.add_patch(plt.Rectangle((off, -off), 544, 544, fill=False,
                                   edgecolor="#9a978f", lw=0.8, zorder=2))
        ax.imshow(img, extent=(0, 544, 0, 544), zorder=3)
        rgb_card = plt.Rectangle((0, 0), 544, 544, fill=False,
                                 edgecolor="#5a5a5a", lw=0.9, zorder=4)
        ax.add_patch(rgb_card)
        # the identical boxes the 3-D panels carry: ground truth plus each
        # space's detections, so the photo and the terrain can be read together
        for cx, cy, w_, h_ in bva[i]:
            ax.add_patch(plt.Rectangle(((cx - w_ / 2) * 544,
                                        (1 - cy - h_ / 2) * 544),
                                       w_ * 544, h_ * 544, fill=False,
                                       edgecolor=C_GT, lw=1.8, zorder=6))
        for key, *_r in PAIR:
            bw = got[key][5]
            for cx, cy in got[key][3][i]:
                ax.add_patch(plt.Rectangle(((cx - bw[0] / 2) * 544,
                                            (1 - cy - bw[1] / 2) * 544),
                                           bw[0] * 544, bw[1] * 544, fill=False,
                                           edgecolor=C_PRED[key], lw=1.3,
                                           alpha=0.95, zorder=5))
        # labels sit OUTSIDE the cards: inside they collide with annotation
        # boxes on some frames and get clipped by the axes on others
        # boxes belong to the RGB frame: clip them to that card so an edge box
        # cannot bleed across the depth card and look like it spans both
        for pt in ax.patches:
            if pt is not rgb_card:
                pt.set_clip_path(rgb_card)
        ax.text(0, 552, "RGB", color=INK2, fontsize=7.5, va="bottom",
                ha="left", clip_on=False, zorder=6)
        ax.text(544 + off, -off - 12, "depth", color=INK2, fontsize=7.5,
                ha="right", va="top", clip_on=False, zorder=6)
        ax.set_xlim(-8, 544 + off + 8)
        ax.set_ylim(-off - 30, 544 + 30)
        ax.set_aspect("equal")
        ax.axis("off")

        zmax = max(got[k][0][i].max() for k in ("siglip", "sam"))
        zmin = min(got[k][0][i].min() for k in ("siglip", "sam"))
        for c, (key, label, *_rest, f1) in enumerate(PAIR):
            s = got[key][0][i]
            box_wh = got[key][5]
            ax = fig.add_subplot(n, 3, r_i * 3 + 2 + c, projection="3d")
            ax.plot_surface(X, Y, s, cmap="magma", vmin=zmin, vmax=zmax,
                            linewidth=0, antialiased=True, rstride=1, cstride=1)
            # the waterline: everything above it is a detection candidate
            ax.plot_surface(X, Y, np.zeros_like(s), color="#3d7bd6", alpha=0.18,
                            linewidth=0, shade=False)

            # Orientation is chosen to match the photo, not matplotlib's default:
            # azim=-90 puts grid columns left-to-right across the screen, and
            # inverting the row axis puts row 0 at the FAR edge -- so the terrain
            # is seen in the same frame as the image beside it. Without this the
            # view is rotated and peaks cannot be matched to crowns by eye.
            ax.view_init(elev=args.elev, azim=args.azim)
            ax.invert_yaxis()

            # Boxes are NOT drawn as 3-D polygons. matplotlib has no true depth
            # sorting between a surface and a polygon, so a box at terrain height
            # is painted over and vanishes -- worst in the near half of the plot.
            # Instead the corners are projected to screen space after layout and
            # drawn as flat overlays, which cannot be occluded by anything.
            for cx, cy, w_, h_ in bva[i]:
                overlays.append((ax, s, cx, cy, w_, h_, C_GT))
            for cx, cy in got[key][3][i]:
                overlays.append((ax, s, cx, cy, box_wh[0], box_wh[1], C_PRED[key]))

            ax.set_zlim(zmin, zmax + 0.44 * (zmax - zmin))
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_facecolor(SURFACE)
            ax.set_box_aspect((1, 1, args.zaspect))
            pk = got[key][3][i]
            tp, fp, fn = match(pk, bva[i])
            ax.set_title(f"{label}  ({f1})\n{len(pk)} peaks · {tp} hit · {fp} false",
                         fontsize=8.5, color=INK, pad=0)

    if args.suptitle:
        fig.suptitle("Score map as terrain, oriented to match the photo — height "
                     "is score minus the detection threshold (blue plane); white "
                     "stems mark the annotated crowns",
                     fontsize=10, color=INK, y=1.0)
    fig.tight_layout()
    fig.canvas.draw()      # freeze the 3-D projection before sampling it

    for ax, s, cx, cy, w_, h_, colour in overlays:
        g = s.shape[0]
        r_ = min(g - 1, max(0, int(cy * g)))
        c_ = min(g - 1, max(0, int(cx * g)))
        z = s[r_, c_] + 0.04 * (s.max() - s.min())
        corners = [((cx - w_ / 2) * g, (cy - h_ / 2) * g),
                   ((cx + w_ / 2) * g, (cy - h_ / 2) * g),
                   ((cx + w_ / 2) * g, (cy + h_ / 2) * g),
                   ((cx - w_ / 2) * g, (cy + h_ / 2) * g)]
        pts = []
        for xx, yy in corners:
            xp, yp, _ = proj3d.proj_transform(xx, yy, z, ax.get_proj())
            pts.append(fig.transFigure.inverted().transform(
                ax.transData.transform((xp, yp))))
        fig.add_artist(MplPolygon(pts, closed=True, transform=fig.transFigure,
                                  facecolor=to_rgba(colour, 0.11),
                                  edgecolor=to_rgba(colour, 0.95),
                                  linewidth=1.3, zorder=50))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=200)
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"mode": args.mode, "shot": args.shot, "seed": args.seed,
         "chosen": order, "all": stats}, indent=2))
    print(f"\nwrote {args.out}\nwrote {args.json}")


if __name__ == "__main__":
    main()
