"""Render every stage of the detector as a standalone PNG for a hand-built figure.

Each panel is produced by the real pipeline functions rather than a redrawing of
them, so the figure cannot drift from the method.  Panels are edge-to-edge with
no titles: labels belong in the diagram tool.

    python scripts/pipeline_step_panels.py --out-dir paper/figures/full_pipeline_step_by_Steps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from scipy import ndimage

from odfund.detector.decode import _merge_fragment_regions, _otsu_atomic_regions, otsu_instance_boxes, select_otsu_classes
from odfund.detector.metrics import support_min_dist
from odfund.detector.otsu import foreground_threshold, multilevel_otsu_thresholds, otsu_threshold
from odfund.detector.prototypes import area_to_core, patch_labels, prototype, pyramid_prototype, whitened_prototype, whitened_pyramid_prototype
from odfund.encoders.backbones import descriptors

INK = "#0b0b0b"
C_POS, C_NEG, C_AMB = "#f97316", "#3d7bd6", "#c9c7c2"
C_GT, C_PRED, C_CUT = "#22d3ee", "#a3e635", "#f59e0b"
AREAS = (25.0, 50.0, 100.0)


def save(figure, path: Path, dpi: int, transparent: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.0,
                   transparent=transparent)
    plt.close(figure)
    print(f"  wrote {path.name}", flush=True)


def bare_image(image, size=544, cmap=None, vmin=None, vmax=None):
    figure = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xlim(0, image.shape[1]); ax.set_ylim(image.shape[0], 0)
    ax.axis("off")
    return figure, ax


def field_3d(field, plane=None, elev=38.0, azim=-58.0, zaspect=0.55,
             plane_colour=C_CUT):
    """The score field as terrain, optionally cut by a translucent threshold."""
    grid = field.shape[0]
    figure = plt.figure(figsize=(6.4, 6.4))
    ax = figure.add_subplot(projection="3d")
    x_grid, y_grid = np.meshgrid(np.arange(grid), np.arange(grid))
    z_min, z_max = float(field.min()), float(field.max())
    ax.plot_surface(x_grid, y_grid, field, cmap="magma", vmin=z_min, vmax=z_max,
                    linewidth=0, antialiased=True, rstride=1, cstride=1)
    if plane is not None:
        ax.plot_surface(x_grid, y_grid, np.full_like(field, plane),
                        color=plane_colour, alpha=0.20, linewidth=0, shade=False)
    ax.view_init(elev=elev, azim=azim)
    ax.invert_yaxis()
    span = max(z_max - z_min, 1e-6)
    low = min(z_min, plane if plane is not None else z_min)
    high = max(z_max, plane if plane is not None else z_max)
    ax.set_zlim(low, high + 0.42 * span)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect((1, 1, zaspect))
    ax.set_axis_off()
    return figure


def draw_boxes(ax, boxes, colour, size=544, linewidth=2.4):
    for cx, cy, width, height in np.asarray(boxes).reshape(-1, 4):
        ax.add_patch(plt.Rectangle(
            ((cx - width / 2) * size, (cy - height / 2) * size),
            width * size, height * size, fill=False, edgecolor=colour,
            linewidth=linewidth))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--cache", type=Path,
                    default=Path("/media/tico/BACKUP-DIDI1/pineapple_feature_cache/"
                                 "fewshot_448.pt"))
    ap.add_argument("--mode", default="rgb+depth")
    ap.add_argument("--shot", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--support-frame", type=int, default=0,
                    help="index within the drawn support set to illustrate")
    ap.add_argument("--query-frame", type=int, default=81)
    ap.add_argument("--query-split", default="val")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("paper/figures/full_pipeline_step_by_Steps"))
    args = ap.parse_args()

    import h5py
    from odfund.data.h5 import PineappleH5

    cached = torch.load(args.cache, map_location="cpu", weights_only=False,
                        mmap=True)
    rtr, dtr, btr = cached["rtr"], cached["dtr"], cached["btr"]
    rva, dva, bva, grid = (cached["rva"], cached["dva"], cached["bva"],
                           int(cached["grid"]))

    train = PineappleH5(args.h5, "train", size=544, augment=False,
                        render_box_targets=False)
    train_rows = [i for i in range(len(train))
                  if train._has_labels[train.indices[i]]]
    with h5py.File(args.h5, "r") as h5:
        block = h5["block"][:]
    train_block = np.asarray([block[train.indices[i]] for i in train_rows])
    rng = np.random.default_rng(args.seed)
    blocks = rng.permutation(np.unique(train_block))[:args.shot]
    pick = np.asarray([rng.choice(np.nonzero(train_block == b)[0])
                       for b in blocks])

    support_desc = descriptors(rtr[pick], dtr[pick], args.mode)
    flat = support_desc.flatten(0, 2).numpy()
    labels = [np.stack([patch_labels(btr[i], grid, core=area_to_core(a))
                        for i in pick]) for a in AREAS]
    ladder = [label.ravel() for label in labels]
    support_boxes = [btr[int(i)] for i in pick]
    min_dist = support_min_dist(support_boxes, grid)

    cosine = pyramid_prototype(flat, ladder)
    whitened = whitened_pyramid_prototype(flat, ladder)
    # The middle rung of the ladder stands in for the prototype wherever a
    # single direction is easier to picture than the averaged one.
    mid = ladder[1]
    positives, negatives = flat[mid == 1], flat[mid == 0]
    raw_direction = prototype(flat, mid)
    white_direction = whitened_prototype(flat, mid)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---- stage 1: the support image and its annotations -------------------
    s_row = int(pick[args.support_frame])
    sample = train[train_rows[s_row]]
    s_rgb = ((sample["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5
             ).clip(0, 255).astype(np.uint8)
    s_depth = ((sample["depth"].numpy()[0] + 1) * 127.5).clip(0, 255).astype(np.uint8)
    s_boxes = btr[s_row]

    save(bare_image(s_rgb)[0], out / "01_support_rgb.png", args.dpi, False)
    save(bare_image(s_depth, cmap="gray")[0], out / "01_support_depth.png",
         args.dpi, False)
    figure, ax = bare_image(s_rgb)
    draw_boxes(ax, s_boxes, C_GT)
    save(figure, out / "02_support_boxes.png", args.dpi, False)

    # ---- stage 2: the frozen encoder's token grid --------------------------
    figure, ax = bare_image(s_rgb)
    for k in range(grid + 1):
        p = k * 544 / grid
        ax.axhline(p, color="white", linewidth=0.6, alpha=0.55)
        ax.axvline(p, color="white", linewidth=0.6, alpha=0.55)
    save(figure, out / "03_token_grid.png", args.dpi, False)

    # The same grid, with every token coloured by the role it plays in the
    # prototype.  The positive cores nest (25% inside 50% inside 100%) and the
    # canopy set is shared by all three scales, so the ladder reads as rings.
    C_SCALE = ("#b91c1c", "#f97316", "#fbbf24")     # 25%, 50%, 100%
    C_CANOPY = "#2563eb"
    cores = [labels[i][args.support_frame] == 1 for i in range(len(AREAS))]
    canopy = labels[-1][args.support_frame] == 0
    overlay = np.zeros((grid, grid, 4), dtype=np.float32)
    overlay[canopy, :3] = matplotlib.colors.to_rgb(C_CANOPY)
    overlay[canopy, 3] = 0.40
    for index in range(len(AREAS) - 1, -1, -1):
        ring = cores[index] if index == 0 else (cores[index] & ~cores[index - 1])
        overlay[ring, :3] = matplotlib.colors.to_rgb(C_SCALE[index])
        overlay[ring, 3] = 0.62
    figure, ax = bare_image(s_rgb)
    ax.imshow(overlay, extent=(0, 544, 544, 0), interpolation="nearest")
    for k in range(grid + 1):
        position = k * 544 / grid
        ax.axhline(position, color="white", linewidth=0.5, alpha=0.45)
        ax.axvline(position, color="white", linewidth=0.5, alpha=0.45)
    save(figure, out / "03_token_grid_prototype_sets.png", args.dpi, False)

    # The same map without the photograph, as a flat layer to composite.
    flat_overlay = np.ones((grid, grid, 3), dtype=np.float32)
    flat_overlay[canopy] = matplotlib.colors.to_rgb(C_CANOPY)
    for index in range(len(AREAS) - 1, -1, -1):
        ring = cores[index] if index == 0 else (cores[index] & ~cores[index - 1])
        flat_overlay[ring] = matplotlib.colors.to_rgb(C_SCALE[index])
    save(bare_image(np.kron(flat_overlay, np.ones((544 // grid, 544 // grid, 1))))[0],
         out / "03_token_grid_prototype_sets_flat.png", args.dpi, False)

    # Per-patch heading: every token projected onto the plane that contains
    # both prototypes, so the arrows and the two directions share one frame.
    # The arrow shows direction only; length is uniform.
    frame_tokens = support_desc[args.support_frame].reshape(
        -1, support_desc.shape[-1]).numpy()
    e1 = raw_direction / (np.linalg.norm(raw_direction) + 1e-9)
    residual = white_direction - (white_direction @ e1) * e1
    e2 = residual / (np.linalg.norm(residual) + 1e-9)
    planar = np.stack([frame_tokens @ e1, frame_tokens @ e2], axis=1)
    planar = planar - planar.mean(0)          # headings relative to this image
    heading = planar / (np.linalg.norm(planar, axis=1, keepdims=True) + 1e-9)
    heading = heading.reshape(grid, grid, 2)

    centres = (np.arange(grid) + 0.5) * 544 / grid
    mesh_x, mesh_y = np.meshgrid(centres, centres)
    for name, backdrop in (("03_token_grid_directions.png", None),
                           ("03_token_grid_prototype_sets_directions.png",
                            overlay)):
        figure, ax = bare_image(s_rgb)
        if backdrop is not None:
            ax.imshow(backdrop, extent=(0, 544, 544, 0), interpolation="nearest")
        for k in range(grid + 1):
            position = k * 544 / grid
            ax.axhline(position, color="white", linewidth=0.4, alpha=0.35)
            ax.axvline(position, color="white", linewidth=0.4, alpha=0.35)
        ax.quiver(mesh_x, mesh_y, heading[..., 0], -heading[..., 1],
                  color="black", angles="xy", scale_units="xy",
                  scale=1 / 5.6, width=0.0055, headwidth=3.6, headlength=4.0,
                  headaxislength=3.4, pivot="middle")
        save(figure, out / name, args.dpi, False)

    crown = cores[-1].ravel()
    canopy_flat = canopy.ravel()
    mean_crown = heading.reshape(-1, 2)[crown].mean(0)
    mean_canopy = heading.reshape(-1, 2)[canopy_flat].mean(0)
    heading_summary = {
        "crown_mean_heading_degrees": float(np.degrees(np.arctan2(*mean_crown[::-1]))),
        "canopy_mean_heading_degrees": float(np.degrees(np.arctan2(*mean_canopy[::-1]))),
        "cosine_direction_degrees": 0.0,
        "whitened_direction_degrees": float(np.degrees(np.arctan2(
            e2 @ white_direction, e1 @ white_direction))),
    }
    print("  headings (degrees in the prototype plane): "
          + ", ".join(f"{k.replace('_degrees','')}={v:.1f}"
                      for k, v in heading_summary.items()), flush=True)

    def feature_pca(token_block):
        """Tokens of one image as RGB via their own three leading components."""
        tokens = np.asarray(token_block, dtype=np.float64)
        centred = tokens - tokens.mean(0)
        _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
        projected = centred @ vt[:3].T
        projected = ((projected - projected.min(0))
                     / (np.ptp(projected, axis=0) + 1e-9))
        return projected.reshape(grid, grid, 3)

    # All three input conditions, so the figure can show what each modality
    # contributes before they are concatenated.  The unsuffixed file stays as
    # the condition the detector is actually running in.
    MODALITIES = (("rgb", "rgb"), ("depth", "depth"), ("rgb+depth", "rgbd"))
    save(bare_image(feature_pca(
            support_desc[args.support_frame].reshape(-1, support_desc.shape[-1]).numpy()))[0],
         out / "04_feature_grid_pca.png", args.dpi, False)
    for modality, tag in MODALITIES:
        block = descriptors(rtr[s_row:s_row + 1], dtr[s_row:s_row + 1], modality)
        save(bare_image(feature_pca(
                block.reshape(-1, block.shape[-1]).numpy()))[0],
             out / f"04_feature_grid_pca_{tag}.png", args.dpi, False)
    # ---- stage 3: the multi-scale patch labels -----------------------------
    # patch_labels uses +1 positive, 0 clear background, -1 ambiguous ring.
    # Background stays transparent so the image reads through it; only the two
    # annotated states are tinted.
    def label_overlay(panel):
        rgba = np.zeros((*panel.shape, 4), dtype=np.float32)
        for value, colour, alpha in ((-1, C_AMB, 0.45), (1, C_POS, 0.60)):
            hit = panel == value
            rgba[hit, :3] = matplotlib.colors.to_rgb(colour)
            rgba[hit, 3] = alpha
        return rgba

    for area, label in zip(AREAS, labels):
        panel = label[args.support_frame]
        figure, ax = bare_image(s_rgb)
        ax.imshow(label_overlay(panel), extent=(0, 544, 544, 0),
                  interpolation="nearest")
        draw_boxes(ax, s_boxes, C_GT, linewidth=1.8)
        save(figure, out / f"05_labels_area{int(area):03d}.png", args.dpi, False)

    # ---- stage 4: what whitening does to the token cloud -------------------
    subset = np.random.default_rng(0)
    keep_p = subset.choice(len(positives), min(4000, len(positives)), replace=False)
    keep_n = subset.choice(len(negatives), min(4000, len(negatives)), replace=False)
    for name, direction in (("06_tokens_cosine.png", raw_direction),
                            ("07_tokens_whitened.png", white_direction)):
        axis1 = direction / (np.linalg.norm(direction) + 1e-9)
        pool = np.concatenate([positives[keep_p], negatives[keep_n]])
        residual = pool - np.outer(pool @ axis1, axis1)
        axis2 = np.linalg.svd(residual - residual.mean(0),
                              full_matrices=False)[2][0]
        figure = plt.figure(figsize=(5.2, 5.2))
        ax = figure.add_axes((0.02, 0.02, 0.96, 0.96))
        for values, colour, size in ((negatives[keep_n], C_NEG, 4),
                                     (positives[keep_p], C_POS, 5)):
            ax.scatter(values @ axis1, values @ axis2, s=size, c=colour,
                       alpha=0.35, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#9a978f")
        save(figure, out / name, args.dpi)

    # ---- stage 4b: why the direction rotates, and what it changes ----------
    # A plane that contains both directions exactly, so the angle drawn is the
    # true angle between them rather than a projection artefact.
    axis_x = raw_direction / (np.linalg.norm(raw_direction) + 1e-9)
    residual_white = white_direction - (white_direction @ axis_x) * axis_x
    axis_y = residual_white / (np.linalg.norm(residual_white) + 1e-9)
    basis = np.stack([axis_x, axis_y], axis=1)
    angle = float(np.degrees(np.arccos(np.clip(
        axis_x @ (white_direction / np.linalg.norm(white_direction)), -1, 1))))

    pos_2d, neg_2d = positives[keep_p] @ basis, negatives[keep_n] @ basis
    pooled = np.concatenate([positives, negatives]).astype(np.float64)
    pooled = pooled - pooled.mean(0)
    covariance_2d = basis.T @ (pooled.T @ pooled / len(pooled)) @ basis
    midpoint = 0.5 * (pos_2d.mean(0) + neg_2d.mean(0))

    whitened_2d = (np.array([axis_x @ white_direction, axis_y @ white_direction])
                   / np.linalg.norm(white_direction))

    def rotation_panel(direction, path):
        """The same cloud and covariance every time; only the arrow moves."""
        figure = plt.figure(figsize=(5.6, 5.6))
        ax = figure.add_axes((0.02, 0.02, 0.96, 0.96))
        ax.scatter(neg_2d[:, 0], neg_2d[:, 1], s=4, c=C_NEG, alpha=0.30,
                   linewidths=0)
        ax.scatter(pos_2d[:, 0], pos_2d[:, 1], s=5, c=C_POS, alpha=0.35,
                   linewidths=0)
        values, vectors = np.linalg.eigh(covariance_2d)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        ellipse_angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
        for scale, width in ((1.0, 2.4), (2.0, 1.4)):
            ax.add_patch(matplotlib.patches.Ellipse(
                midpoint, 2 * scale * np.sqrt(values[0]),
                2 * scale * np.sqrt(values[1]), angle=ellipse_angle, fill=False,
                edgecolor=INK, linewidth=width, alpha=0.75, linestyle="--"))
        reach = 2.2 * np.sqrt(values[0])
        ax.annotate("", xy=midpoint + 0.45 * reach * direction, xytext=midpoint,
                    arrowprops=dict(arrowstyle="-|>", color="#dc2626",
                                    linewidth=1.6, linestyle=(0, (4.0, 2.0)),
                                    mutation_scale=16, shrinkA=0, shrinkB=0))
        # Equal aspect on a 15:1 covariance collapses the panel to a hairline,
        # so the window is squared on the wider axis.
        half = 3.0 * np.sqrt(values[0])
        ax.set_xlim(midpoint[0] - half, midpoint[0] + half)
        ax.set_ylim(midpoint[1] - half, midpoint[1] + half)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#9a978f")
        save(figure, path, args.dpi)

    # Before: the plain mean difference, which lies along the axis the cloud is
    # stretched along.  After: the whitened direction.
    rotation_panel(np.array([1.0, 0.0]),
                   out / "07b_direction_rotation_before.png")
    rotation_panel(whitened_2d, out / "07b_direction_rotation.png")

    # ---- stage 5: the query score field ------------------------------------
    query_desc = descriptors(rva[args.query_frame:args.query_frame + 1],
                             dva[args.query_frame:args.query_frame + 1],
                             args.mode).flatten(0, 2).numpy()
    query = PineappleH5(args.h5, args.query_split, size=544, augment=False,
                        render_box_targets=False)
    query_rows = [i for i in range(len(query))
                  if query._has_labels[query.indices[i]]]
    q_sample = query[query_rows[args.query_frame]]
    q_rgb = ((q_sample["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5
             ).clip(0, 255).astype(np.uint8)
    q_depth = ((q_sample["depth"].numpy()[0] + 1) * 127.5
               ).clip(0, 255).astype(np.uint8)
    q_boxes = bva[args.query_frame]
    save(bare_image(q_rgb)[0], out / "08_query_rgb.png", args.dpi, False)
    # The query carries both channels, exactly as the support image does.
    save(bare_image(q_depth, cmap="gray")[0], out / "08_query_depth.png",
         args.dpi, False)
    figure, ax = bare_image(q_rgb)
    draw_boxes(ax, q_boxes, C_GT)
    save(figure, out / "08_query_groundtruth.png", args.dpi, False)

    save(bare_image(feature_pca(query_desc))[0],
         out / "08_query_feature_grid_pca.png", args.dpi, False)
    for modality, tag in MODALITIES:
        block = descriptors(rva[args.query_frame:args.query_frame + 1],
                            dva[args.query_frame:args.query_frame + 1], modality)
        save(bare_image(feature_pca(
                block.reshape(-1, block.shape[-1]).numpy()))[0],
             out / f"08_query_feature_grid_pca_{tag}.png", args.dpi, False)

    fields = {}
    for name, proto in (("cosine", cosine), ("whitened", whitened)):
        field = (query_desc @ proto).reshape(grid, grid)
        fields[name] = field
        save(bare_image(field, cmap="magma")[0],
             out / f"09_score_field_{name}.png", args.dpi, False)

    # Per-token score change, each field standardised so only the *ranking*
    # change shows: warm = whitening suppresses, cool = whitening promotes.
    z = lambda f: (f - f.mean()) / (f.std() + 1e-9)
    delta = z(fields["whitened"]) - z(fields["cosine"])
    limit = float(np.abs(delta).max())
    figure, ax = bare_image(np.kron(delta, np.ones((544 // grid, 544 // grid))),
                            cmap="coolwarm_r", vmin=-limit, vmax=limit)
    save(figure, out / "09b_score_change_whitening.png", args.dpi, False)
    figure, ax = bare_image(q_rgb)
    ax.imshow(delta, cmap="coolwarm_r", vmin=-limit, vmax=limit, alpha=0.60,
              extent=(0, 544, 544, 0), interpolation="nearest")
    draw_boxes(ax, q_boxes, C_GT, linewidth=1.8)
    save(figure, out / "09b_score_change_whitening_overlay.png", args.dpi, False)

    # ---- stage 6: why the class count is fitted ----------------------------
    for name, field in fields.items():
        values = field.ravel()
        figure = plt.figure(figsize=(6.0, 3.2))
        ax = figure.add_axes((0.03, 0.10, 0.94, 0.87))
        ax.hist(values, bins=64, color="#6b7280", edgecolor="none")
        two = otsu_threshold(values)
        three = multilevel_otsu_thresholds(values, 3)
        ax.axvline(two, color=C_CUT, linewidth=2.6)
        for cut in three:
            ax.axvline(cut, color=C_PRED, linewidth=2.0, linestyle="--")
        ax.set_yticks([]); ax.set_xticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#9a978f")
        save(figure, out / f"10_score_histogram_{name}.png", args.dpi)

    # ---- stage 7: mask, split, merge, boxes --------------------------------
    _chosen, prior, by_class = select_otsu_classes(
        list((flat @ whitened).reshape(len(pick), grid, grid)),
        support_boxes, min_dist, salience_recall_quantile=0.15)
    field = fields["whitened"]
    n_classes = int(prior["n_classes"])
    threshold = foreground_threshold(field, n_classes)
    mask = field >= threshold
    upscale = 544 // grid
    # The same two fields as terrain: the cosine one keeps its two-class cut,
    # the whitened one the class count the support set selected.
    for name, cut, colour in (
            ("cosine", otsu_threshold(fields["cosine"]), C_CUT),
            ("whitened", threshold, C_PRED)):
        save(field_3d(fields[name]),
             out / f"09_score_field_{name}_3d.png", args.dpi)
        save(field_3d(fields[name], plane=cut, plane_colour=colour),
             out / f"09_score_field_{name}_3d_plane.png", args.dpi)

    big_mask = np.kron(mask, np.ones((upscale, upscale), bool))
    save(bare_image(np.where(big_mask[..., None],
                             np.array([163, 230, 53]), np.array([255, 255, 255])
                             ).astype(np.uint8))[0],
         out / "11_otsu_mask.png", args.dpi, False)
    # The same mask laid over the query, so the foreground can be read against
    # the crowns it is meant to cover.
    mask_rgba = np.zeros((*big_mask.shape, 4), dtype=np.float32)
    mask_rgba[big_mask, :3] = matplotlib.colors.to_rgb(C_PRED)
    mask_rgba[big_mask, 3] = 0.50
    figure, ax = bare_image(q_rgb)
    ax.imshow(mask_rgba, extent=(0, 544, 544, 0), interpolation="nearest")
    save(figure, out / "11_otsu_mask_overlay.png", args.dpi, False)

    boxes, quality, centres, _mask, _labels, detail = otsu_instance_boxes(
        field, prior)
    atomic = _otsu_atomic_regions(field, mask, int(prior["min_dist"]),
                                  np.asarray(prior["box_templates"]),
                                  float(prior["split_cost_threshold"]))
    merged, _n = _merge_fragment_regions(
        atomic, np.asarray(prior["box_templates"]), int(prior["min_dist"]) / grid)
    for name, regions in (("12_regions_split.png", atomic),
                          ("13_regions_merged.png", merged)):
        painted = np.zeros((grid, grid), dtype=np.int32)
        for index, region in enumerate(regions, start=1):
            painted[region] = index
        colours = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(regions), 1)))
        canvas = np.ones((grid, grid, 3))
        for index in range(1, len(regions) + 1):
            canvas[painted == index] = colours[index - 1][:3]
        save(bare_image(np.kron(canvas, np.ones((upscale, upscale, 1))))[0],
             out / name, args.dpi, False)
        # Same region colours, over the query image.
        rgba = np.zeros((grid, grid, 4), dtype=np.float32)
        for index in range(1, len(regions) + 1):
            hit = painted == index
            rgba[hit, :3] = colours[index - 1][:3]
            rgba[hit, 3] = 0.55
        figure, ax = bare_image(q_rgb)
        ax.imshow(np.kron(rgba, np.ones((upscale, upscale, 1))),
                  extent=(0, 544, 544, 0), interpolation="nearest")
        if "merged" in name:
            # The merged regions are what the boxes are decoded from, so the
            # predicted boxes belong on this panel.  Ground truth stays off it.
            draw_boxes(ax, boxes, C_PRED)
        save(figure, out / name.replace(".png", "_overlay.png"), args.dpi, False)

    figure, ax = bare_image(q_rgb)
    draw_boxes(ax, q_boxes, C_GT)
    draw_boxes(ax, boxes, C_PRED)
    save(figure, out / "14_final_boxes.png", args.dpi, False)

    (out / "steps.json").write_text(json.dumps({
        "encoder_cache": str(args.cache),
        "mode": args.mode, "shot": args.shot, "seed": args.seed,
        "support_frame_row": int(s_row), "query_frame": args.query_frame,
        "grid": grid, "areas": list(AREAS),
        "prototype_rotation_degrees": angle,
        "patch_headings": heading_summary,
        "otsu_classes_selected": n_classes,
        "support_iou_f1_by_classes": by_class,
        "otsu_threshold": float(threshold),
        "foreground_fraction": float(mask.mean()),
        "atomic_regions": len(atomic), "merged_regions": len(merged),
        "accepted_boxes": int(len(boxes)),
        "n_ground_truth": int(len(q_boxes)),
    }, indent=2))
    print(f"\nwrote {out}/steps.json")


if __name__ == "__main__":
    main()
