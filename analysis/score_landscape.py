"""Otsu-mask diagnostic for the exact images and fields in Figure 4.

For each encoder and query frame, this script computes Otsu's threshold from
the 1,024 raw score values, thresholds the 32x32 score field, decodes adaptive
instances with the support-conditioned split/merge pipeline, and overlays the
nearest-neighbour-upsampled mask and boxes on RGB. The original score landscape
remains beside the overlay so the two thresholds can be compared visually.

Usage:
    python scripts/score_landscape_otsu.py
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
from matplotlib.patches import Patch, Polygon as MplPolygon
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import torch
from scipy import ndimage

# These scripts import their siblings in analysis/, which is a plain
# directory rather than an installed package, so the repository root has
# to be importable when the file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.score_landscape_3d import (
    C_GT, C_PRED, INK, INK2, PAIR, SURFACE, score_val,
)
from odfund import paths
from odfund.detector.decode import fit_otsu_instance_prior, otsu_instance_boxes, select_otsu_classes
from odfund.detector.geometry import match, match_iou
from odfund.detector.metrics import pick_threshold
from odfund.detector.otsu import otsu_threshold
from analysis._feature_cache import ensure_cache

C_OTSU_PLANE = "#f59e0b"


def nearest_mask(mask: np.ndarray, output_size: int) -> np.ndarray:
    """Nearest-neighbour upsampling, asserted exact for Figure 4's 32->544 grid."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != mask.shape[1] or output_size % mask.shape[0]:
        raise ValueError(
            f"cannot exactly replicate mask {mask.shape} to {output_size}x{output_size}")
    scale = output_size // mask.shape[0]
    return np.repeat(np.repeat(mask, scale, axis=0), scale, axis=1)


def add_box(ax, box, colour, size=544, linewidth=1.5, zorder=6):
    cx, cy, width, height = box
    ax.add_patch(plt.Rectangle(
        ((cx - width / 2) * size, (1 - cy - height / 2) * size),
        width * size, height * size, fill=False, edgecolor=colour,
        linewidth=linewidth, zorder=zorder))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=paths.dataset,
                    default=paths.dataset("pineapple_960x544.h5"))
    ap.add_argument("--query-split", default="val")
    ap.add_argument("--positive-support-only", action="store_true",
                    help="match caches built from annotated non-empty supports")
    ap.add_argument("--radio-cache", type=Path)
    ap.add_argument("--dinov2-cache", type=Path)
    ap.add_argument("--mode", default="rgb+depth")
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--shot", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, nargs="+", default=[81, 6])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--elev", type=float, default=62.0)
    ap.add_argument("--azim", type=float, default=-86.0)
    ap.add_argument("--zaspect", type=float, default=0.75)
    ap.add_argument("--overlay-alpha", type=float, default=0.42)
    ap.add_argument("--background-dim", type=float, default=0.52)
    ap.add_argument(
        "--prototype", choices=("cosine", "whitened"), default="cosine",
        help="whitened replaces the cosine margin with the support Fisher direction")
    ap.add_argument(
        "--shrinkage", default="auto",
        help="identity weight when shrinking the support token covariance; "
             "'auto' scales it by the token-to-dimension ratio")
    ap.add_argument(
        "--otsu-classes", default="2",
        help="number of Otsu classes, or 'auto' to select it on support F1")
    ap.add_argument(
        "--local-mean-subtraction", action="store_true",
        help="diagnostic only: run Otsu on score minus its Gaussian local mean")
    ap.add_argument(
        "--local-mean-sigma-scale", type=float, default=0.5,
        help="Gaussian sigma as a fraction of support-derived min_dist")
    ap.add_argument(
        "--quality-threshold-scale", type=float, default=1.0,
        help="relax the support-fitted mask-geometry cutoff to recover partial objects")
    ap.add_argument(
        "--salience-recall-quantile", type=float, default=0.15,
        help="support-object prominence quantile used to recover strong rejected masks")
    ap.add_argument("--out", type=Path,
                    default=Path("paper/figures/score_landscape_4_otsu.pdf"))
    ap.add_argument("--json", type=Path,
                    default=Path("reports/score_landscape_4_otsu.json"))
    args = ap.parse_args()
    if not 0 <= args.overlay_alpha <= 1:
        raise SystemExit("--overlay-alpha must be in [0, 1]")
    if not 0 <= args.background_dim <= 1:
        raise SystemExit("--background-dim must be in [0, 1]")
    if not 0 < args.quality_threshold_scale <= 1:
        raise SystemExit("--quality-threshold-scale must be in (0, 1]")
    if not 0 <= args.salience_recall_quantile <= 1:
        raise SystemExit("--salience-recall-quantile must be in [0, 1]")
    if args.local_mean_sigma_scale <= 0:
        raise SystemExit("--local-mean-sigma-scale must be positive")
    if args.shrinkage not in ("auto", "ledoit-wolf"):
        try:
            if not 0 <= float(args.shrinkage) < 1:
                raise ValueError
        except ValueError:
            raise SystemExit("--shrinkage must be 'auto', 'ledoit-wolf', or a value in [0, 1)")
    if args.otsu_classes != "auto":
        try:
            requested_classes = int(args.otsu_classes)
        except ValueError:
            raise SystemExit("--otsu-classes must be an integer or 'auto'")
        if requested_classes < 2:
            raise SystemExit("--otsu-classes must be at least 2")
    else:
        requested_classes = None
    field_name = ("local-contrast field" if args.local_mean_subtraction
                  else "whitened field" if args.prototype == "whitened"
                  else "score field")

    pairs = [list(row) for row in PAIR]
    if args.radio_cache is not None:
        pairs[0][4] = str(args.radio_cache)
    if args.dinov2_cache is not None:
        pairs[1][4] = str(args.dinov2_cache)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    got = {}
    for key, label, encoder, adaptor, cache_name, resolution in pairs:
        print(f"[{label}]", flush=True)
        cache = Path(cache_name)
        created = ensure_cache(
            encoder, adaptor, cache, args.h5, resolution, args.batch, device)
        got[key] = score_val(
            cache, args.h5, args.mode, args.areas, args.shot, args.seed,
            query_split=args.query_split,
            positive_support_only=args.positive_support_only,
            prototype_kind=args.prototype, shrinkage=args.shrinkage)
        if created and not args.keep_cache:
            cache.unlink()

    local_mean_sigma = {}
    if args.local_mean_subtraction:
        for key, *_ in pairs:
            shifted, boxes, grid, peaks_, min_dist, box_wh, threshold, support = got[key]
            sigma = max(0.5, float(min_dist) * args.local_mean_sigma_scale)

            def residual(field):
                field = np.asarray(field, dtype=np.float32)
                return field - ndimage.gaussian_filter(
                    field, sigma=sigma, mode="nearest")

            support_scores = [residual(score) for score in support["scores"]]
            raw_query = shifted + threshold
            query_scores = np.stack([residual(score) for score in raw_query])
            threshold = pick_threshold(
                support_scores, support["boxes"], min_dist, box_wh,
                iou_threshold=0.5)
            support = dict(support)
            support["scores"] = support_scores
            support["local_mean_sigma"] = sigma
            got[key] = (query_scores - threshold, boxes, grid, peaks_, min_dist,
                        box_wh, float(threshold), support)
            local_mean_sigma[key] = sigma

    priors, class_selection = {}, {}
    for key, *_ in pairs:
        support = got[key][7]
        fit_kwargs = dict(
            quality_threshold_scale=args.quality_threshold_scale,
            salience_recall_quantile=args.salience_recall_quantile)
        if requested_classes is None:
            chosen, priors[key], support_f1 = select_otsu_classes(
                support["scores"], support["boxes"], support["min_dist"],
                **fit_kwargs)
            class_selection[key] = {"selected": int(chosen),
                                    "support_iou_f1_by_classes": support_f1}
            print(f"    Otsu classes selected on support: {chosen} "
                  f"({support_f1})", flush=True)
        else:
            priors[key] = fit_otsu_instance_prior(
                support["scores"], support["boxes"], support["min_dist"],
                n_classes=requested_classes, **fit_kwargs)
            class_selection[key] = {"selected": int(requested_classes),
                                    "support_iou_f1_by_classes": None}

    from odfund.data.h5 import PineappleH5
    validation = PineappleH5(
        args.h5, args.query_split, size=544, augment=False,
        render_box_targets=False)
    validation_rows = [
        i for i in range(len(validation))
        if validation._has_labels[validation.indices[i]]
    ]

    reference_boxes = got[pairs[0][0]][1]
    grid = got[pairs[0][0]][2]
    if grid != 32 or 544 % grid:
        raise RuntimeError(f"expected Figure 4's 32x32 grid, got {grid}x{grid}")
    x_grid, y_grid = np.meshgrid(np.arange(grid), np.arange(grid))
    figure = plt.figure(figsize=(16.0, 4.05 * len(args.frames)))
    figure.patch.set_facecolor(SURFACE)
    overlays_3d = []
    metadata = []

    for row, frame in enumerate(args.frames):
        dataset_row = validation_rows[frame]
        h5_row = int(validation.indices[dataset_row])
        sample = validation[dataset_row]
        with h5py.File(args.h5, "r") as h5:
            raw_image_id = h5["image_id"][h5_row] if "image_id" in h5 else h5_row
        image_id = (raw_image_id.decode("utf-8")
                    if isinstance(raw_image_id, bytes) else str(raw_image_id))
        rgb = ((sample["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5)
        rgb = rgb.clip(0, 255).astype(np.uint8)
        depth = ((sample["depth"].numpy()[0] + 1) * 127.5)
        depth = depth.clip(0, 255).astype(np.uint8)

        row_record = {"frame": int(frame), "h5_row": h5_row,
                      "image_id": image_id,
                      "n_gt": int(len(reference_boxes[frame]))}
        decoded = {}
        for key, label, *_ in pairs:
            shifted = got[key][0][frame]
            support_threshold = got[key][6]
            raw = shifted + support_threshold
            boxes, quality, centers, mask_grid, instance_labels, detail = (
                otsu_instance_boxes(raw, priors[key]))
            decoded[key] = {
                "raw": raw,
                "boxes": boxes,
                "quality": quality,
                "centers": centers,
                "mask": mask_grid,
                "instances": instance_labels,
                "detail": detail,
            }

        # Column 1: the same stacked RGB+Depth input used in Figure 4.
        ax = figure.add_subplot(len(args.frames), 5, row * 5 + 1)
        offset = 62
        ax.imshow(depth, cmap="gray",
                  extent=(offset, 544 + offset, -offset, 544 - offset), zorder=1)
        ax.add_patch(plt.Rectangle(
            (offset, -offset), 544, 544, fill=False,
            edgecolor="#9a978f", linewidth=0.8, zorder=2))
        ax.imshow(rgb, extent=(0, 544, 0, 544), zorder=3)
        rgb_card = plt.Rectangle(
            (0, 0), 544, 544, fill=False, edgecolor="#5a5a5a",
            linewidth=0.9, zorder=4)
        ax.add_patch(rgb_card)
        for box in reference_boxes[frame]:
            add_box(ax, box, C_GT, linewidth=1.8)
        for key, *_ in pairs:
            for box in decoded[key]["boxes"]:
                add_box(ax, box, C_PRED[key], linewidth=1.2)
        for patch in ax.patches:
            if patch is not rgb_card:
                patch.set_clip_path(rgb_card)
        ax.text(0, 552, f"RGB · {image_id}", color=INK2, fontsize=10.5,
                va="bottom", ha="left", clip_on=False, zorder=8)
        ax.text(544 + offset, -offset - 12, "depth", color=INK2, fontsize=10.5,
                ha="right", va="top", clip_on=False, zorder=8)
        ax.set_xlim(-8, 544 + offset + 8)
        ax.set_ylim(-offset - 30, 544 + 30)
        ax.set_aspect("equal")
        ax.axis("off")

        shifted_fields = [got[key][0][frame] for key, *_ in pairs]
        z_min = min(field.min() for field in shifted_fields)
        z_max = max(field.max() for field in shifted_fields)

        for encoder_column, (key, label, *_rest) in enumerate(pairs):
            shifted = got[key][0][frame]
            support_threshold = got[key][6]
            raw = decoded[key]["raw"]
            boxes = decoded[key]["boxes"]
            quality = decoded[key]["quality"]
            centers = decoded[key]["centers"]
            mask_grid = decoded[key]["mask"]
            detail = decoded[key]["detail"]
            otsu = detail["otsu_threshold"]
            mask_image = nearest_mask(mask_grid, 544)
            foreground_fraction = float(mask_grid.mean())
            point_tp, point_fp, point_fn = match(
                centers, reference_boxes[frame])
            iou_tp, iou_fp, iou_fn = match_iou(
                boxes, reference_boxes[frame], 0.5)
            row_record[key] = {
                "label": label,
                "n_classes": int(priors[key]["n_classes"]),
                "support_threshold": float(support_threshold),
                "otsu_threshold": float(otsu),
                "otsu_minus_support": float(otsu - support_threshold),
                "foreground_cells": int(mask_grid.sum()),
                "foreground_fraction": foreground_fraction,
                "predicted_boxes": boxes.tolist(),
                "box_quality": quality.tolist(),
                "point_match": {"tp": int(point_tp), "fp": int(point_fp),
                                "fn": int(point_fn)},
                "iou_match": {"tp": int(iou_tp), "fp": int(iou_fp),
                              "fn": int(iou_fn)},
                "decoder": detail,
            }

            # Overlay column: retain RGB texture, dim the inferred background,
            # and tint only Otsu-positive token cells in the encoder colour.
            overlay_column = 2 + encoder_column * 2
            ax = figure.add_subplot(
                len(args.frames), 5, row * 5 + overlay_column)
            shown = rgb.astype(np.float32) / 255.0
            shown[~mask_image] *= args.background_dim
            colour = np.asarray(to_rgba(C_PRED[key])[:3], dtype=np.float32)
            shown[mask_image] = (
                (1 - args.overlay_alpha) * shown[mask_image]
                + args.overlay_alpha * colour)
            ax.imshow(shown, interpolation="nearest")
            for box in reference_boxes[frame]:
                # imshow's image coordinates use y downward in this panel.
                cx, cy, width, height = box
                ax.add_patch(plt.Rectangle(
                    ((cx - width / 2) * 544, (cy - height / 2) * 544),
                    width * 544, height * 544, fill=False,
                    edgecolor=C_GT, linewidth=1.5))
            for cx, cy, width, height in boxes:
                ax.add_patch(plt.Rectangle(
                    ((cx - width / 2) * 544, (cy - height / 2) * 544),
                    width * 544, height * 544, fill=False,
                    edgecolor=C_PRED[key], linewidth=1.6))
            n_classes = int(priors[key]["n_classes"])
            tau_o = ("$\\tau_{\\mathrm{O}}$" if n_classes == 2
                     else f"$\\tau_{{\\mathrm{{O}}}}^{{({n_classes})}}$")
            ax.set_title(
                f"{label}: Otsu instances\n"
                f"{tau_o}$\\,{{=}}\\,{otsu:.3f}$ · "
                f"{len(boxes)} boxes · {iou_tp} IoU TP",
                fontsize=10.5, color=INK, pad=5)
            ax.set_xlim(0, 544)
            ax.set_ylim(544, 0)
            ax.axis("off")

            # Landscape column: retain the support-threshold plane at zero and
            # add the query-specific Otsu plane in orange.
            landscape_column = 3 + encoder_column * 2
            ax = figure.add_subplot(
                len(args.frames), 5, row * 5 + landscape_column,
                projection="3d")
            ax.plot_surface(
                x_grid, y_grid, shifted, cmap="magma", vmin=z_min, vmax=z_max,
                linewidth=0, antialiased=True, rstride=1, cstride=1)
            ax.plot_surface(
                x_grid, y_grid, np.zeros_like(shifted), color="#3d7bd6",
                alpha=0.16, linewidth=0, shade=False)
            otsu_shifted = otsu - support_threshold
            ax.plot_surface(
                x_grid, y_grid, np.full_like(shifted, otsu_shifted),
                color=C_OTSU_PLANE, alpha=0.18, linewidth=0, shade=False)
            ax.view_init(elev=args.elev, azim=args.azim)
            ax.invert_yaxis()
            for box in reference_boxes[frame]:
                overlays_3d.append((ax, shifted, *box, C_GT))
            for cx, cy, width, height in boxes:
                overlays_3d.append(
                    (ax, shifted, cx, cy, width, height, C_PRED[key]))
            span = max(z_max - z_min, 1e-6)
            plane_min = min(0.0, otsu_shifted)
            plane_max = max(0.0, otsu_shifted)
            ax.set_zlim(min(z_min, plane_min), max(z_max, plane_max) + 0.42 * span)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_facecolor(SURFACE)
            ax.set_box_aspect((1, 1, args.zaspect))
            ax.set_title(
                f"{label}: {field_name}\n"
                f"$\\tau^*={support_threshold:.3f}$ · "
                f"{tau_o}$\\,{{=}}\\,{otsu:.3f}$",
                fontsize=10.5, color=INK, pad=1)
        metadata.append(row_record)

    figure.legend(
        handles=[
            Patch(facecolor="none", edgecolor=C_GT, linewidth=1.8,
                  label="ground truth"),
            Patch(facecolor=to_rgba(C_PRED["dino_v2"], 0.42),
                  edgecolor=C_PRED["dino_v2"],
                  label="RADIO Otsu mask + adaptive box"),
            Patch(facecolor=to_rgba(C_PRED["dinov2_real"], 0.42),
                  edgecolor=C_PRED["dinov2_real"],
                  label="DINOv2-B Otsu mask + adaptive box"),
            Patch(facecolor=to_rgba("#3d7bd6", 0.16), edgecolor="#3d7bd6",
                  label="support threshold $\\tau^*$"),
            Patch(facecolor=to_rgba(C_OTSU_PLANE, 0.18), edgecolor=C_OTSU_PLANE,
                  label="Otsu threshold $\\tau_{\\mathrm{O}}$"),
            Line2D([], [], color="none", label=(
                "whitened prototype · Otsu order fitted on support"
                if args.prototype == "whitened" else "background dimmed")),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.002), ncol=6,
        frameon=False, fontsize=9.2)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.canvas.draw()

    # Project box corners after layout so they remain visible above 3-D surfaces.
    for ax, field, cx, cy, width, height, colour in overlays_3d:
        row_idx = min(grid - 1, max(0, int(cy * grid)))
        col_idx = min(grid - 1, max(0, int(cx * grid)))
        z_value = field[row_idx, col_idx] + 0.04 * (field.max() - field.min())
        corners = [
            ((cx - width / 2) * grid, (cy - height / 2) * grid),
            ((cx + width / 2) * grid, (cy - height / 2) * grid),
            ((cx + width / 2) * grid, (cy + height / 2) * grid),
            ((cx - width / 2) * grid, (cy + height / 2) * grid),
        ]
        projected = []
        for x_value, y_value in corners:
            x_proj, y_proj, _ = proj3d.proj_transform(
                x_value, y_value, z_value, ax.get_proj())
            projected.append(figure.transFigure.inverted().transform(
                ax.transData.transform((x_proj, y_proj))))
        figure.add_artist(MplPolygon(
            projected, closed=True, transform=figure.transFigure,
            facecolor=to_rgba(colour, 0.10), edgecolor=to_rgba(colour, 0.95),
            linewidth=1.15, zorder=50))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, bbox_inches="tight", dpi=200)
    figure.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(figure)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({
        "diagnostic": ("per-query Otsu threshold over 1024 local-contrast scores"
                       if args.local_mean_subtraction else
                       "exact per-query Otsu threshold over all 1024 raw scores"),
        "score_source": ("prototype dot products minus Gaussian local mean"
                         if args.local_mean_subtraction else
                         "raw prototype dot products before support-threshold subtraction"),
        "local_mean_subtraction": {
            "enabled": args.local_mean_subtraction,
            "sigma_scale_from_support_min_dist": args.local_mean_sigma_scale,
            "sigma_grid_cells": local_mean_sigma,
        },
        "prototype": {
            "kind": args.prototype,
            "shrinkage": args.shrinkage if args.prototype == "whitened" else None,
            "definition": (
                "Sigma^-1 (mu_pos - mu_neg) over support tokens, averaged over "
                "the radius ladder" if args.prototype == "whitened"
                else "unit(mean positive) - unit(mean background), averaged over "
                     "the radius ladder"),
        },
        "otsu_classes": {
            "requested": args.otsu_classes,
            "per_encoder": class_selection,
            "criterion": ("support IoU F1, smallest count on ties"
                          if requested_classes is None else "fixed"),
        },
        "mask": "raw_score >= top-class Otsu threshold, per image per encoder",
        "upsampling": "exact nearest-neighbour replication from 32x32 to 544x544",
        "overlay": {
            "alpha": args.overlay_alpha,
            "background_dim": args.background_dim,
        },
        "decoder": {
            "pipeline": ("Otsu mask -> support-scale watershed split -> "
                         "support-shape fragment merge -> adaptive box"),
            "configuration": "support annotations only; query labels used for reporting",
            "priors": {
                key: {
                    "n_support_objects": int(priors[key]["n_support_objects"]),
                    "n_support_activation_objects": int(
                        priors[key]["n_support_activation_objects"]),
                    "n_fragmented_support_objects": int(
                        priors[key]["n_fragmented_support_objects"]),
                    "n_classes": int(priors[key]["n_classes"]),
                    "quality_threshold": float(priors[key]["quality_threshold"]),
                    "quality_threshold_base": float(
                        priors[key]["quality_threshold_base"]),
                    "quality_threshold_scale": float(
                        priors[key]["quality_threshold_scale"]),
                    "salience_recall_quantile": float(
                        priors[key]["salience_recall_quantile"]),
                    "salience_threshold": float(
                        priors[key]["salience_threshold"]),
                    "split_cost_threshold": float(
                        priors[key]["split_cost_threshold"]),
                    "support_iou_f1": float(priors[key]["support_iou_f1"]),
                    "activation_wh_median": np.median(
                        priors[key]["templates"], axis=0).tolist(),
                    "mask_to_box_scale_median": np.median(
                        priors[key]["scale"], axis=0).tolist(),
                }
                for key, *_ in pairs
            },
        },
        "mode": args.mode,
        "query_split": args.query_split,
        "shot": args.shot,
        "seed": args.seed,
        "frames": args.frames,
        "images": metadata,
    }, indent=2))
    print(f"\nwrote {args.out}\nwrote {args.json}")


if __name__ == "__main__":
    main()
