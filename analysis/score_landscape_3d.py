"""The score map as 3-D terrain over the image: why AUC and detection disagree.

The detector turns each image into a 32x32 grid of scores and then keeps only
patches that are higher than all eight of their neighbours. That makes the
score map a landscape and the detector a summit-finder. AUC, by contrast,
compares the *height* of every patch and never asks whether a patch is a summit.

This renders that landscape for two frozen dense feature encoders:

    RADIO DINOv2 head
    DINOv2-B real encoder

Height is plotted as `score - threshold`, so the flat translucent plane at z=0
is the detection threshold: anything poking through it is a detection
candidate. That makes the two spaces directly comparable despite their scores
living on different scales.

Unless explicit frame indices are supplied, every validation frame is scored
in both spaces and ranked by the point-matched false-positive-count difference.
The chosen frames and their counts are written to the JSON alongside.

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
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as MplPolygon
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import torch

from odfund.detector.decode import region_boxes
from odfund.detector.geometry import match, match_iou, peaks
from odfund.detector.metrics import pick_region_threshold, pick_threshold, support_min_dist
from odfund.detector.prototypes import area_to_core, patch_labels, prototype, pyramid_prototype, whitened_pyramid_prototype
# These scripts import their siblings in analysis/, which is a plain
# directory rather than an installed package, so the repository root has
# to be importable when the file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis._feature_cache import ensure_cache

RADIO_ROOT = Path("/home/tico/Desktop/research/RADIO-Det/RADIO")
PAIR = [
    ("dino_v2", "RADIO DINOv2 head", "radio", "dino_v2",
     "data/cache/fewshot_512_radio_dinov2.pt", 512),
    ("dinov2_real", "DINOv2-B real encoder", "dinov2", None,
     "data/cache/fewshot_448.pt", 448),
]
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
# footprint colours: cyan reads as "given", lime as "predicted", and
# both stay legible over magma's purple-to-orange ramp
C_GT = "#22d3ee"                     # ground truth, everywhere
C_PRED = {"dino_v2": "#a3e635", "dinov2_real": "#f472b6"}


def score_val(cache: Path, h5_path, mode, areas, shot, seed, *,
              query_split="val", positive_support_only=False,
              prototype_kind="cosine", shrinkage=0.15):
    """Return fixed-decoder fields plus support context for diagnostics."""
    from odfund.data.h5 import PineappleH5

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [
        i for i in range(len(tr))
        if tr._has_labels[tr.indices[i]] and
        (not positive_support_only or tr._box_count[tr.indices[i]] > 0)
    ]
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
    label_ladder = [L[pick].ravel() for L in lab]
    if prototype_kind == "whitened":
        proto = whitened_pyramid_prototype(sup_d, label_ladder, shrinkage)
    elif prototype_kind == "cosine":
        proto = pyramid_prototype(sup_d, label_ladder)
    else:
        raise ValueError(f"unknown prototype kind: {prototype_kind}")

    sup_boxes = [btr[i] for i in pick]
    min_dist = support_min_dist(sup_boxes, grid)
    sup_wh = np.concatenate([x[:, 2:] for x in sup_boxes if len(x)])
    box_wh = sup_wh.mean(0)
    sup_scores = list((sup_d @ proto).reshape(len(pick), grid, grid))
    thr = pick_threshold(sup_scores, sup_boxes, min_dist, box_wh,
                         iou_threshold=0.5)
    s = (desc(rva, dva) @ proto).reshape(len(rva), grid, grid)
    pk = [peaks(s[i], min_dist, thr) for i in range(len(rva))]
    # Detections are drawn at the support set's mean box size, as the pipeline does.
    del b, rtr, dtr, rva, dva
    # Keep the support threshold as a final tuple element so diagnostic figures
    # can recover the raw field as (shifted_field + threshold). Existing tuple
    # positions stay unchanged for the original Figure 4 generator.
    support_context = {
        "scores": sup_scores,
        "boxes": sup_boxes,
        "min_dist": int(min_dist),
        "pick": pick.tolist(),
    }
    support_context["query_split"] = query_split
    return (s - thr, bva, grid, pk, min_dist, box_wh, float(thr),
            support_context)


def score_val_regions(cache: Path, h5_path, mode, shot, seed,
                      nms_iou=0.5, iou_threshold=0.5):
    """Score and decode validation images with the variable-region pipeline."""
    from odfund.data.h5 import PineappleH5

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False,
                     render_box_targets=False)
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
            out = norm(r)
        elif mode == "depth":
            out = norm(d)
        else:
            out = torch.cat([norm(r), norm(d)], 1)
            out = out / (out.norm(dim=1, keepdim=True) + 1e-9)
        return out.numpy()

    rng = np.random.default_rng(seed)
    blocks = rng.permutation(np.unique(tr_block))[:shot]
    pick = np.array([
        rng.choice(np.nonzero(tr_block == capture_block)[0])
        for capture_block in blocks
    ])
    # V2 uses every patch whose centre lies in the full annotated support box.
    labels = np.stack([
        patch_labels(boxes, grid, core=area_to_core(100.0)) for boxes in btr
    ])
    support_desc = desc(rtr, dtr, pick)
    proto = prototype(support_desc, labels[pick].ravel())
    if proto is None:
        raise RuntimeError("support episode did not contain usable foreground/background patches")

    support_boxes = [btr[i] for i in pick]
    min_dist = support_min_dist(support_boxes, grid)
    support_scores = list(
        (support_desc @ proto).reshape(len(pick), grid, grid))
    threshold = pick_region_threshold(
        support_scores, support_boxes, min_dist,
        nms_iou=nms_iou, iou_threshold=iou_threshold,
        q_min=0.50, q_max=0.99, q_step=0.02)
    raw_scores = (desc(rva, dva) @ proto).reshape(len(rva), grid, grid)

    predicted_boxes, centers = [], []
    for score in raw_scores:
        boxes, _, seed_centers = region_boxes(
            score, threshold, min_dist, nms_iou=nms_iou)
        predicted_boxes.append(boxes)
        centers.append(seed_centers)

    del b, rtr, dtr, rva, dva
    return (raw_scores - threshold, bva, grid, predicted_boxes, centers,
            min_dist, float(threshold))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--mode", default="rgb+depth")
    ap.add_argument("--decoder", choices=["fixed", "regions"], default="fixed",
                    help="fixed support-size boxes or the V2 watershed regions")
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-img", type=int, default=2)
    ap.add_argument("--frames", type=int, nargs="+", default=None,
                    help="explicit validation frame indices; default ranks every "
                         "frame by the false-positive gap between the two encoders")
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
    for key, label, enc, adaptor, cache, res in PAIR:
        print(f"[{label}]", flush=True)
        cache = Path(cache)
        created = ensure_cache(enc, adaptor, cache, args.h5, res, args.batch, dev)
        if args.decoder == "regions":
            got[key] = score_val_regions(
                cache, args.h5, args.mode, args.shot, args.seed)
        else:
            got[key] = score_val(cache, args.h5, args.mode, args.areas,
                                 args.shot, args.seed)
        if created and not args.keep_cache:
            cache.unlink()

    reference_key = PAIR[0][0]
    comparison_key = PAIR[1][0]
    bva = got[reference_key][1]
    grid = got[reference_key][2]
    # Rank frames by the second encoder's false-positive count minus the first
    # encoder's; selection is by measurement, not by eye.
    stats = []
    for i in range(len(bva)):
        row = {"i": i, "n_gt": len(bva[i])}
        for k, *_ in PAIR:
            if args.decoder == "regions":
                pred_boxes, centers = got[k][3][i], got[k][4][i]
                tp, fp, fn = match(centers, bva[i])
                iou_tp, iou_fp, iou_fn = match_iou(pred_boxes, bva[i], 0.5)
                row[k] = {
                    "tp": int(tp), "fp": int(fp), "fn": int(fn),
                    "n_peak": int(len(centers)),
                    "iou_tp": int(iou_tp), "iou_fp": int(iou_fp),
                    "iou_fn": int(iou_fn),
                }
            else:
                tp, fp, fn = match(got[k][3][i], bva[i])
                row[k] = {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                          "n_peak": int(len(got[k][3][i]))}
        row["fp_gap"] = row[comparison_key]["fp"] - row[reference_key]["fp"]
        row["total_fp"] = sum(row[k]["fp"] for k, *_ in PAIR)
        stats.append(row)
    if args.frames:
        by_i = {r["i"]: r for r in stats}
        order = [by_i[i] for i in args.frames]
        print("\nchosen frames (explicit --frames):")
    elif args.decoder == "regions":
        # Select by a declared measurement: frames where V2 creates the most
        # unmatched regions across the two encoders. This exposes the failure
        # mode without choosing examples by eye.
        order = sorted(stats, key=lambda r: (-r["total_fp"], -r["n_gt"], r["i"]))[
            :args.n_img]
        print("\nchosen frames (ranked by total V2 point false positives):")
    else:
        order = sorted(stats, key=lambda r: (-r["fp_gap"], -r["n_gt"]))[:args.n_img]
        print("\nchosen frames (ranked by real DINOv2-B false positives minus "
              "RADIO DINOv2 head's):")
    for r in order:
        unit = "regions" if args.decoder == "regions" else "peaks"
        print(f"  val#{r['i']:3d}  gt {r['n_gt']:2d} | RADIO DINOv2 head "
              f"{r[reference_key]['n_peak']:2d} {unit} "
              f"({r[reference_key]['fp']} false) | real DINOv2-B "
              f"{r[comparison_key]['n_peak']:2d} {unit} "
              f"({r[comparison_key]['fp']} false)")

    from odfund.data.h5 import PineappleH5
    va = PineappleH5(args.h5, "val", size=544, augment=False, render_box_targets=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]

    n = len(order)
    if args.decoder == "regions":
        fig = plt.figure(figsize=(12.0, 4.1 * n))
    else:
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
            if args.decoder == "regions":
                for cx, cy, bw, bh in got[key][3][i]:
                    ax.add_patch(plt.Rectangle(
                        ((cx - bw / 2) * 544, (1 - cy - bh / 2) * 544),
                        bw * 544, bh * 544, fill=False,
                        edgecolor=C_PRED[key], lw=1.3, alpha=0.95, zorder=5))
                centers = got[key][4][i]
                if len(centers):
                    ax.scatter(centers[:, 0] * 544, (1 - centers[:, 1]) * 544,
                               s=13, c=C_PRED[key], edgecolors=INK,
                               linewidths=0.35, zorder=7)
            else:
                bw = got[key][5]
                for cx, cy in got[key][3][i]:
                    ax.add_patch(plt.Rectangle(((cx - bw[0] / 2) * 544,
                                                (1 - cy - bw[1] / 2) * 544),
                                               bw[0] * 544, bw[1] * 544,
                                               fill=False,
                                               edgecolor=C_PRED[key], lw=1.3,
                                               alpha=0.95, zorder=5))
        # labels sit OUTSIDE the cards: inside they collide with annotation
        # boxes on some frames and get clipped by the axes on others
        # boxes belong to the RGB frame: clip them to that card so an edge box
        # cannot bleed across the depth card and look like it spans both
        for pt in ax.patches:
            if pt is not rgb_card:
                pt.set_clip_path(rgb_card)
        ax.text(0, 552, "RGB", color=INK2, fontsize=10.5, va="bottom",
                ha="left", clip_on=False, zorder=6)
        ax.text(544 + off, -off - 12, "depth", color=INK2, fontsize=10.5,
                ha="right", va="top", clip_on=False, zorder=6)
        ax.set_xlim(-8, 544 + off + 8)
        ax.set_ylim(-off - 30, 544 + 30)
        ax.set_aspect("equal")
        ax.axis("off")

        zmax = max(got[k][0][i].max() for k, *_ in PAIR)
        zmin = min(got[k][0][i].min() for k, *_ in PAIR)
        for c, (key, label, *_rest) in enumerate(PAIR):
            s = got[key][0][i]
            ax = fig.add_subplot(n, 3, r_i * 3 + 2 + c, projection="3d")
            ax.plot_surface(X, Y, s, cmap="magma", vmin=zmin, vmax=zmax,
                            linewidth=0, antialiased=True, rstride=1, cstride=1)
            # the waterline: everything above it is a detection candidate
            ax.plot_surface(X, Y, np.zeros_like(s), color="#3d7bd6", alpha=0.18,
                            linewidth=0, shade=False)
            if args.decoder == "regions":
                # The contour on the threshold plane is the exact binary mask
                # fed to connected components and watershed.
                if (s >= 0).any() and (s < 0).any():
                    ax.contour(X, Y, (s >= 0).astype(float), levels=[0.5],
                               zdir="z", offset=0, colors=[C_PRED[key]],
                               linewidths=1.1)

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
            if args.decoder == "regions":
                for cx, cy, w_, h_ in got[key][3][i]:
                    overlays.append((ax, s, cx, cy, w_, h_, C_PRED[key]))
                centers = got[key][4][i]
                if len(centers):
                    cell_x = np.minimum((centers[:, 0] * grid).astype(int), grid - 1)
                    cell_y = np.minimum((centers[:, 1] * grid).astype(int), grid - 1)
                    peak_z = s[cell_y, cell_x] + 0.035 * (zmax - zmin)
                    ax.scatter(centers[:, 0] * grid, centers[:, 1] * grid, peak_z,
                               s=16, c=C_PRED[key], edgecolors=INK,
                               linewidths=0.4, depthshade=False)
            else:
                box_wh = got[key][5]
                for cx, cy in got[key][3][i]:
                    overlays.append((ax, s, cx, cy, box_wh[0], box_wh[1],
                                     C_PRED[key]))

            ax.set_zlim(zmin, zmax + 0.44 * (zmax - zmin))
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            ax.set_facecolor(SURFACE)
            ax.set_box_aspect((1, 1, args.zaspect))
            if args.decoder == "regions":
                pred, centers = got[key][3][i], got[key][4][i]
                point_tp, point_fp, _ = match(centers, bva[i])
                iou_tp, _, _ = match_iou(pred, bva[i], 0.5)
                title = (f"{label}\n{len(bva[i])} GT · {len(pred)} regions\n"
                         f"{point_fp} point FP · {iou_tp} IoU TP")
            else:
                pk = got[key][3][i]
                tp, fp, _ = match(pk, bva[i])
                title = f"{label}\n{len(pk)} peaks · {tp} hit · {fp} false"
            ax.set_title(title, fontsize=11.5, color=INK, pad=0)

    if args.suptitle:
        fig.suptitle("Score map as terrain, oriented to match the photo — height "
                     "is score minus the detection threshold (blue plane); white "
                     "stems mark the annotated crowns",
                     fontsize=13, color=INK, y=1.0)
    if args.decoder == "regions":
        fig.legend(
            handles=[
                Patch(facecolor="none", edgecolor=C_GT, linewidth=1.8,
                      label="ground truth"),
                Patch(facecolor="none", edgecolor=C_PRED["dino_v2"],
                      linewidth=1.5, label="RADIO region"),
                Patch(facecolor="none", edgecolor=C_PRED["dinov2_real"],
                      linewidth=1.5, label="DINOv2-B region"),
                Line2D([], [], marker="o", linestyle="none", markersize=5,
                       markerfacecolor="#d9d9d9", markeredgecolor=INK,
                       label="watershed seed"),
                Patch(facecolor=to_rgba("#3d7bd6", 0.18), edgecolor="#3d7bd6",
                      label="support-fit threshold plane"),
            ],
            loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=5,
            frameon=False, fontsize=9.5,
        )
        fig.tight_layout(rect=(0, 0.045, 1, 1))
    else:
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
    if args.decoder == "regions":
        matching = {
            "point": ("one-to-one bipartite matching of each watershed seed "
                      "inside a ground-truth box"),
            "iou": "one-to-one bipartite box matching at IoU >= 0.5",
        }
        threshold_selection = "support-set region IoU F1 at IoU >= 0.5"
        geometry_source = "threshold mask and watershed regions; support labels only"
    else:
        matching = ("one-to-one bipartite point matching when a predicted "
                    "centre lies inside a ground-truth box")
        threshold_selection = "support-set IoU F1 at IoU >= 0.5"
        geometry_source = "annotated support boxes only"
    args.json.write_text(json.dumps(
        {"mode": args.mode, "decoder": args.decoder,
         "shot": args.shot, "seed": args.seed,
         "matching": matching,
         "threshold_selection": threshold_selection,
         "geometry_source": geometry_source,
         "chosen": order, "all": stats}, indent=2))
    print(f"\nwrote {args.out}\nwrote {args.json}")


if __name__ == "__main__":
    main()
