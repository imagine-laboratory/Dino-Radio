"""Emit every stage of the score-landscape figure as a separate PNG.

`score_landscape_otsu.py` composes one multi-panel figure.  For a hand-built
diagram the pieces are more useful on their own, so this renders the same
stages -- input, Otsu foreground, and score field, each with and without boxes
-- as standalone images at print resolution.

The detector is the current one: whitened support prototype, token-to-dimension
shrinkage, and the Otsu class count fitted on support.

    python scripts/score_landscape_panels.py --frames 81 6 --out-dir paper/figures/lands_scape_sbs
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
import numpy as np
from matplotlib.colors import to_rgba

from odfund.detector.decode import otsu_instance_boxes, select_otsu_classes
from odfund.detector.geometry import match_iou
# These scripts import their siblings in analysis/, which is a plain
# directory rather than an installed package, so the repository root has
# to be importable when the file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.score_landscape_3d import (
    C_GT, C_PRED, PAIR, SURFACE, score_val,
)
from analysis.score_landscape import nearest_mask
from analysis._feature_cache import ensure_cache

C_OTSU_PLANE = "#f59e0b"


def save(figure, path: Path, dpi: int, transparent: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.0,
                   transparent=transparent,
                   facecolor="none" if transparent else SURFACE)
    plt.close(figure)
    print(f"  wrote {path.name}", flush=True)


def image_panel(image, size, boxes=None, gt=None, colour=None,
                linewidth=2.2) -> plt.Figure:
    """An image drawn edge to edge, optionally with boxes in image coordinates."""
    figure = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.imshow(image, interpolation="nearest")
    for box_set, box_colour in ((gt, C_GT), (boxes, colour)):
        for cx, cy, width, height in (box_set if box_set is not None else []):
            ax.add_patch(plt.Rectangle(
                ((cx - width / 2) * size, (cy - height / 2) * size),
                width * size, height * size, fill=False,
                edgecolor=box_colour, linewidth=linewidth))
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.axis("off")
    return figure


def field_panel(field, grid, boxes, gt, colour, elev, azim, zaspect,
                otsu_shifted) -> plt.Figure:
    """The score field as 3-D terrain, with the Otsu plane through it."""
    figure = plt.figure(figsize=(6.4, 6.4))
    ax = figure.add_subplot(projection="3d")
    x_grid, y_grid = np.meshgrid(np.arange(grid), np.arange(grid))
    z_min, z_max = float(field.min()), float(field.max())
    ax.plot_surface(x_grid, y_grid, field, cmap="magma", vmin=z_min, vmax=z_max,
                    linewidth=0, antialiased=True, rstride=1, cstride=1)
    ax.plot_surface(x_grid, y_grid, np.full_like(field, otsu_shifted),
                    color=C_OTSU_PLANE, alpha=0.18, linewidth=0, shade=False)
    for box_set, box_colour in ((gt, C_GT), (boxes, colour)):
        for cx, cy, width, height in (box_set if box_set is not None else []):
            row = min(grid - 1, max(0, int(cy * grid)))
            column = min(grid - 1, max(0, int(cx * grid)))
            z = field[row, column] + 0.04 * (z_max - z_min)
            corners = np.array([
                [(cx - width / 2) * grid, (cy - height / 2) * grid],
                [(cx + width / 2) * grid, (cy - height / 2) * grid],
                [(cx + width / 2) * grid, (cy + height / 2) * grid],
                [(cx - width / 2) * grid, (cy + height / 2) * grid],
                [(cx - width / 2) * grid, (cy - height / 2) * grid]])
            ax.plot(corners[:, 0], corners[:, 1], z, color=box_colour,
                    linewidth=2.0, zorder=50)
    ax.view_init(elev=elev, azim=azim)
    ax.invert_yaxis()
    span = max(z_max - z_min, 1e-6)
    ax.set_zlim(min(z_min, otsu_shifted), max(z_max, otsu_shifted) + 0.42 * span)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect((1, 1, zaspect))
    ax.set_axis_off()
    return figure


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--radio-cache", type=Path,
                    default=Path("/media/tico/BACKUP-DIDI1/pineapple_feature_cache/"
                                 "fewshot_512_radio_dinov2.pt"))
    ap.add_argument("--dinov2-cache", type=Path,
                    default=Path("/media/tico/BACKUP-DIDI1/pineapple_feature_cache/"
                                 "fewshot_448.pt"))
    ap.add_argument("--frames", nargs="+", type=int, default=[81, 6])
    ap.add_argument("--mode", default="rgb+depth")
    ap.add_argument("--shot", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--areas", nargs="+", type=float, default=[25, 50, 100])
    ap.add_argument("--query-split", default="val")
    ap.add_argument("--prototype", choices=("cosine", "whitened"),
                    default="whitened")
    ap.add_argument("--shrinkage", default="auto")
    ap.add_argument("--otsu-classes", default="auto")
    ap.add_argument("--salience-recall-quantile", type=float, default=0.15)
    ap.add_argument("--quality-threshold-scale", type=float, default=1.0)
    ap.add_argument("--overlay-alpha", type=float, default=0.42)
    ap.add_argument("--background-dim", type=float, default=0.52)
    ap.add_argument("--elev", type=float, default=38.0)
    ap.add_argument("--azim", type=float, default=-58.0)
    ap.add_argument("--zaspect", type=float, default=0.55)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("paper/figures/lands_scape_sbs"))
    args = ap.parse_args()

    caches = {"dino_v2": args.radio_cache, "dinov2_real": args.dinov2_cache}
    got, priors, classes = {}, {}, {}
    for key, label, encoder, adaptor, _default_cache, resolution in PAIR:
        cache = Path(caches[key])
        print(f"[{label}] {cache}", flush=True)
        ensure_cache(encoder, adaptor, cache, args.h5, resolution, 16,
                     "cuda")
        got[key] = score_val(cache, args.h5, args.mode, args.areas, args.shot,
                             args.seed, query_split=args.query_split,
                             prototype_kind=args.prototype,
                             shrinkage=args.shrinkage)
        support = got[key][7]
        fit = dict(quality_threshold_scale=args.quality_threshold_scale,
                   salience_recall_quantile=args.salience_recall_quantile)
        if args.otsu_classes == "auto":
            chosen, priors[key], by_class = select_otsu_classes(
                support["scores"], support["boxes"], support["min_dist"], **fit)
            classes[key] = {"selected": int(chosen),
                            "support_iou_f1_by_classes": by_class}
            print(f"    Otsu classes {chosen} {by_class}", flush=True)
        else:
            from odfund.detector.decode import fit_otsu_instance_prior
            priors[key] = fit_otsu_instance_prior(
                support["scores"], support["boxes"], support["min_dist"],
                n_classes=int(args.otsu_classes), **fit)
            classes[key] = {"selected": int(args.otsu_classes),
                            "support_iou_f1_by_classes": None}

    from odfund.data.h5 import PineappleH5
    query = PineappleH5(args.h5, args.query_split, size=544, augment=False,
                        render_box_targets=False)
    query_rows = [i for i in range(len(query))
                  if query._has_labels[query.indices[i]]]

    reference_boxes = got[PAIR[0][0]][1]
    grid = got[PAIR[0][0]][2]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    record = {"pipeline": {"prototype": args.prototype,
                           "shrinkage": args.shrinkage,
                           "otsu_classes": args.otsu_classes,
                           "per_encoder_classes": classes},
              "mode": args.mode, "shot": args.shot, "seed": args.seed,
              "query_split": args.query_split, "frames": args.frames,
              "panels": {}}

    for frame in args.frames:
        dataset_row = query_rows[frame]
        h5_row = int(query.indices[dataset_row])
        sample = query[dataset_row]
        with h5py.File(args.h5, "r") as h5:
            raw_id = h5["image_id"][h5_row] if "image_id" in h5 else h5_row
        image_id = raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)
        stem = f"frame{frame:03d}_{image_id}"
        rgb = ((sample["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5
               ).clip(0, 255).astype(np.uint8)
        depth = ((sample["depth"].numpy()[0] + 1) * 127.5
                 ).clip(0, 255).astype(np.uint8)
        gt = reference_boxes[frame]

        save(image_panel(rgb, 544), args.out_dir / f"{stem}_01_rgb.png",
             args.dpi, False)
        save(image_panel(np.stack([depth] * 3, axis=-1), 544),
             args.out_dir / f"{stem}_02_depth.png", args.dpi, False)
        # The stacked input card: depth behind, RGB in front, exactly the
        # composition the combined figure uses, minus every box.
        figure = plt.figure(figsize=(6.4, 6.4))
        ax = figure.add_axes((0, 0, 1, 1))
        offset = 62
        ax.imshow(depth, cmap="gray",
                  extent=(offset, 544 + offset, -offset, 544 - offset), zorder=1)
        ax.add_patch(plt.Rectangle((offset, -offset), 544, 544, fill=False,
                                   edgecolor="#9a978f", linewidth=1.0, zorder=2))
        ax.imshow(rgb, extent=(0, 544, 0, 544), zorder=3)
        ax.add_patch(plt.Rectangle((0, 0), 544, 544, fill=False,
                                   edgecolor="#5a5a5a", linewidth=1.1, zorder=4))
        ax.set_xlim(-8, 544 + offset + 8)
        ax.set_ylim(-offset - 12, 544 + 12)
        ax.set_aspect("equal")
        ax.axis("off")
        save(figure, args.out_dir / f"{stem}_03_rgb_depth_stack.png",
             args.dpi, True)
        save(image_panel(rgb, 544, gt=gt),
             args.out_dir / f"{stem}_04_rgb_groundtruth.png", args.dpi, False)

        frame_record = {"image_id": image_id, "h5_row": h5_row,
                        "n_ground_truth": int(len(gt)), "encoders": {}}
        for key, label, *_ in PAIR:
            shifted = got[key][0][frame]
            support_threshold = got[key][6]
            raw = shifted + support_threshold
            boxes, quality, centres, mask_grid, _labels, detail = (
                otsu_instance_boxes(raw, priors[key]))
            mask_image = nearest_mask(mask_grid, 544)
            colour = C_PRED[key]
            short = "radio" if key == "dino_v2" else "dinov2"

            shown = rgb.astype(np.float32) / 255.0
            shown[~mask_image] *= args.background_dim
            tint = np.asarray(to_rgba(colour)[:3], dtype=np.float32)
            shown[mask_image] = ((1 - args.overlay_alpha) * shown[mask_image]
                                 + args.overlay_alpha * tint)
            save(image_panel(shown, 544),
                 args.out_dir / f"{stem}_05_{short}_otsu_mask.png",
                 args.dpi, False)
            save(image_panel(shown, 544, boxes=boxes, gt=gt, colour=colour),
                 args.out_dir / f"{stem}_06_{short}_otsu_mask_boxes.png",
                 args.dpi, False)
            # A clean binary mask, useful as a diagram layer on its own.
            save(image_panel(np.where(mask_image[..., None],
                                      np.asarray(to_rgba(colour)[:3]) * 255,
                                      np.full(3, 255.0)).astype(np.uint8), 544),
                 args.out_dir / f"{stem}_07_{short}_otsu_binary.png",
                 args.dpi, False)

            otsu_shifted = detail["otsu_threshold"] - support_threshold
            save(field_panel(shifted, grid, None, None, colour, args.elev,
                             args.azim, args.zaspect, otsu_shifted),
                 args.out_dir / f"{stem}_08_{short}_field.png", args.dpi, True)
            save(field_panel(shifted, grid, boxes, gt, colour, args.elev,
                             args.azim, args.zaspect, otsu_shifted),
                 args.out_dir / f"{stem}_09_{short}_field_boxes.png",
                 args.dpi, True)

            tp, fp, fn = match_iou(boxes, gt, 0.5)
            frame_record["encoders"][short] = {
                "label": label,
                "n_classes": int(priors[key]["n_classes"]),
                "otsu_threshold": float(detail["otsu_threshold"]),
                "support_threshold": float(support_threshold),
                "foreground_fraction": float(mask_grid.mean()),
                "n_boxes": int(len(boxes)),
                "iou_match": {"tp": int(tp), "fp": int(fp), "fn": int(fn)},
            }
        record["panels"][stem] = frame_record

    (args.out_dir / "panels.json").write_text(json.dumps(record, indent=2))
    print(f"\nwrote {args.out_dir}/panels.json")


if __name__ == "__main__":
    main()
