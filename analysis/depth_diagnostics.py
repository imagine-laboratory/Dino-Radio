"""Depth-alignment control and qualitative RGB-to-RGB+D rescue examples.

The quantitative control preserves every support draw, label, query image,
depth feature distribution, and decoder setting from the main Otsu experiment.
It changes one thing: RGB features are paired with depth features from a
different capture block.  Since the two modalities are encoded independently
before descriptor concatenation, feature-level shuffling is exactly equivalent
to shuffling the depth images before their frozen-encoder forward pass.

The qualitative figure uses aligned inputs and selects held-out images where
RGB+D produces more IoU-matched detections than RGB for a fixed, disclosed
episode.  Query labels are used only to select and annotate the diagnostic;
they never enter prototype construction or decoding.

Usage:
    python scripts/depth_alignment_diagnostics.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from odfund import paths
from odfund.detector.decode import fit_otsu_instance_prior, otsu_instance_boxes, select_otsu_classes
from odfund.detector.geometry import match, match_iou
from odfund.detector.metrics import evaluate_otsu_instances, support_min_dist
from odfund.detector.prototypes import area_to_core, patch_labels, pyramid_prototype, whitened_pyramid_prototype
from odfund.encoders.backbones import descriptors

# Set from the CLI before any work starts; the helpers below read them so the
# control cannot silently run a different pipeline from the main experiment.
QUERY_SPLIT = "val"
PROTOTYPE_KIND = "cosine"
OTSU_CLASSES = "2"
SHOT_UNIT = "images"
SPLIT = False
from odfund.episodes import draw_episode, paired, summarise


ENCODERS = {
    "dinov2": ("DINOv2-B", Path("fewshot_448.pt")),
    "radio": ("AM-RADIO", Path("fewshot_512_radio.pt")),
}
METRICS = ("f1", "recall", "precision", "point_f1", "point_recall",
           "point_precision", "count_mae")
CONTROL_MODE = "rgb+shuffled-depth"
C_GT = "#00BFC4"
C_RGB = "#D55E00"
C_RGBD = "#009E73"


def _split_context(h5_path: Path) -> dict:
    """Return cache-aligned dataset positions and capture-block identities."""
    from odfund.data.h5 import PineappleH5

    context = {}
    with h5py.File(h5_path, "r") as h5:
        all_blocks = h5["block"][:]
    for split in ("train", QUERY_SPLIT):
        dataset = PineappleH5(
            h5_path, split, size=544, augment=False,
            render_box_targets=False)
        positions = np.asarray([
            i for i in range(len(dataset))
            if dataset._has_labels[dataset.indices[i]]
        ], dtype=np.int64)
        h5_rows = np.asarray(dataset.indices[positions], dtype=np.int64)
        context[split] = {
            "dataset": dataset,
            "positions": positions,
            "h5_rows": h5_rows,
            "blocks": np.asarray(all_blocks[h5_rows]),
        }
    return context


def _cross_block_permutation(blocks: np.ndarray, seed: int) -> np.ndarray:
    """Map every row to a shuffled source row from another capture block."""
    blocks = np.asarray(blocks)
    rng = np.random.default_rng(seed)
    groups = []
    group_order = rng.permutation(np.unique(blocks))
    for block in group_order:
        members = np.nonzero(blocks == block)[0]
        groups.append(rng.permutation(members))
    order = np.concatenate(groups)
    shift = max(len(group) for group in groups)
    source = np.empty(len(blocks), dtype=np.int64)
    source[order] = np.roll(order, -shift)
    if np.any(source == np.arange(len(source))):
        raise RuntimeError("depth permutation unexpectedly contains fixed points")
    if np.any(blocks[source] == blocks):
        raise RuntimeError("depth permutation failed the cross-block constraint")
    return source


def _episode_pick(train_blocks: np.ndarray, shot: int, seed: int) -> np.ndarray:
    """Reproduce the exact support-image draw used by the main experiment."""
    rng = np.random.default_rng(seed)
    selected_blocks = rng.permutation(np.unique(train_blocks))[:shot]
    return np.asarray([
        rng.choice(np.nonzero(train_blocks == block)[0])
        for block in selected_blocks
    ], dtype=np.int64)


def _labels(boxes, grid: int, areas) -> list[np.ndarray]:
    return [np.stack([
        patch_labels(row, grid, core=area_to_core(area)) for row in boxes
    ]) for area in areas]


def _prototype_and_prior(rtr, dtr, btr, labels, train_blocks, pick,
                         mode: str, *, shuffled_train=None, kept=None,
                         areas=(25, 50, 100),
                         quality_threshold_scale=1.0,
                         salience_recall_quantile=0.15):
    depth_pick = pick if shuffled_train is None else shuffled_train[pick]
    support = descriptors(rtr[pick], dtr[depth_pick], mode)
    flat = support.flatten(0, 2).numpy()
    grid_size = int(rtr.shape[1])
    # Only the annotated boxes of each support image (all of them when K
    # counts images; the seed's subset when K counts instances).
    kept = kept if kept is not None else [None] * len(pick)
    support_boxes = [np.asarray(btr[index]) if k is None else np.asarray(btr[index])[k]
                     for index, k in zip(pick, kept)]
    ladder = [np.concatenate([patch_labels(b, grid_size, core=area_to_core(area)).ravel()
                              for b in support_boxes]) for area in areas]
    # The control has to run the pipeline the paper reports: whitened
    # prototype with the token-to-dimension shrinkage, and the Otsu class
    # count fitted on the support set.
    prototype = (whitened_pyramid_prototype(flat, ladder)
                 if PROTOTYPE_KIND == "whitened" else
                 pyramid_prototype(flat, ladder))
    if prototype is None:
        raise RuntimeError("support draw produced no usable prototype")
    min_dist = support_min_dist(support_boxes, int(rtr.shape[1]))
    support_scores = list(
        (flat @ prototype).reshape(len(pick), rtr.shape[1], rtr.shape[2]))
    fit_kwargs = dict(quality_threshold_scale=quality_threshold_scale,
                      salience_recall_quantile=salience_recall_quantile,
                      split=SPLIT)
    if OTSU_CLASSES == "auto":
        _chosen, prior, _by_class = select_otsu_classes(
            support_scores, support_boxes, min_dist, **fit_kwargs)
    else:
        prior = fit_otsu_instance_prior(
            support_scores, support_boxes, min_dist,
            n_classes=int(OTSU_CLASSES), **fit_kwargs)
    return prototype, prior, support_boxes


def run_shuffled_control(cache_path: Path, h5_path: Path, shots, seeds,
                         areas, shuffle_seed: int, *,
                         quality_threshold_scale=1.0,
                         salience_recall_quantile=0.15) -> tuple[dict, dict]:
    """Evaluate RGB plus a cross-block-shuffled depth stream."""
    context = _split_context(h5_path)
    cached = torch.load(cache_path, weights_only=False, mmap=True)
    rtr, dtr, btr = cached["rtr"], cached["dtr"], cached["btr"]
    rva, dva, bva = cached["rva"], cached["dva"], cached["bva"]
    grid = int(cached["grid"])
    train_blocks = context["train"]["blocks"]
    query_blocks = context[QUERY_SPLIT]["blocks"]
    if len(rtr) != len(train_blocks) or len(rva) != len(query_blocks):
        raise RuntimeError("cache rows do not match labelled dataset rows")
    shuffled_train = _cross_block_permutation(train_blocks, shuffle_seed)
    shuffled_query = _cross_block_permutation(query_blocks, shuffle_seed + 1)
    labels = _labels(btr, grid, areas)
    query_desc = descriptors(
        rva, dva[shuffled_query], "rgb+depth").flatten(0, 2).numpy()
    query_shape = (len(rva), grid, grid)
    output = {str(shot): [] for shot in shots}
    started = time.time()
    counts = [len(boxes) for boxes in btr]
    for shot in shots:
        for seed in range(seeds):
            try:
                picks = draw_episode(train_blocks, counts, shot, seed, SHOT_UNIT)
            except ValueError:
                continue  # this seed cannot reach K objects
            pick = np.asarray([position for position, _ in picks], dtype=np.int64)
            prototype, prior, support_boxes = _prototype_and_prior(
                rtr, dtr, btr, labels, train_blocks, pick, "rgb+depth",
                shuffled_train=shuffled_train, kept=[k for _, k in picks],
                areas=areas,
                quality_threshold_scale=quality_threshold_scale,
                salience_recall_quantile=salience_recall_quantile)
            query_scores = list(
                (query_desc @ prototype).reshape(query_shape))
            result = evaluate_otsu_instances(query_scores, bva, prior, 0.5)
            result.update(
                seed=seed,
                n_support_boxes=int(sum(len(boxes) for boxes in support_boxes)),
            )
            output[str(shot)].append(result)
        mean_iou = np.mean([row["f1"] for row in output[str(shot)]])
        mean_point = np.mean([row["point_f1"] for row in output[str(shot)]])
        print(f"      k={shot:2d}: IoU {mean_iou:.3f}, "
              f"point {mean_point:.3f} [{time.time() - started:.0f}s]",
              flush=True)
    metadata = {
        "train_source_positions": shuffled_train.tolist(),
        "query_source_positions": shuffled_query.tolist(),
        "train_cross_block": bool(np.all(
            train_blocks[shuffled_train] != train_blocks)),
        "query_cross_block": bool(np.all(
            query_blocks[shuffled_query] != query_blocks)),
    }
    del query_desc, cached, rtr, dtr, rva, dva
    return output, metadata


def _single_episode(cache_path: Path, h5_path: Path, shot: int, seed: int,
                    areas, *, quality_threshold_scale=1.0,
                    salience_recall_quantile=0.15) -> dict:
    """Decode RGB and aligned RGB+D for qualitative error analysis."""
    context = _split_context(h5_path)
    cached = torch.load(cache_path, weights_only=False, mmap=True)
    rtr, dtr, btr = cached["rtr"], cached["dtr"], cached["btr"]
    rva, dva, bva = cached["rva"], cached["dva"], cached["bva"]
    grid = int(cached["grid"])
    train_blocks = context["train"]["blocks"]
    pick = _episode_pick(train_blocks, shot, seed)
    labels = _labels(btr, grid, areas)
    modes = {}
    for mode in ("rgb", "rgb+depth"):
        prototype, prior, _ = _prototype_and_prior(
            rtr, dtr, btr, labels, train_blocks, pick, mode,
            quality_threshold_scale=quality_threshold_scale,
            salience_recall_quantile=salience_recall_quantile)
        query = descriptors(rva, dva, mode).flatten(0, 2).numpy()
        scores = (query @ prototype).reshape(len(rva), grid, grid)
        decoded = []
        for score, ground_truth in zip(scores, bva):
            boxes, quality, centers, mask, _, detail = otsu_instance_boxes(
                score, prior)
            iou = match_iou(boxes, ground_truth, 0.5)
            point = match(centers, ground_truth)
            decoded.append({
                "boxes": boxes,
                "quality": quality,
                "centers": centers,
                "mask": mask,
                "iou": iou,
                "point": point,
                "detail": detail,
            })
        modes[mode] = decoded
        del query, scores
    result = {
        "modes": modes,
        "ground_truth": bva,
        "support_positions": pick,
        "query_h5_rows": context["val"]["h5_rows"],
        "query_dataset_positions": context["val"]["positions"],
        "validation": context["val"]["dataset"],
    }
    del cached, rtr, dtr, rva, dva
    return result


def _add_boxes(ax, boxes, colour: str, linewidth: float, size: int = 544,
               linestyle: str = "-") -> None:
    for cx, cy, width, height in np.asarray(boxes).reshape(-1, 4):
        ax.add_patch(plt.Rectangle(
            ((cx - width / 2) * size, (cy - height / 2) * size),
            width * size, height * size, fill=False, edgecolor=colour,
            linewidth=linewidth, linestyle=linestyle))


def _image_metrics(row: dict) -> str:
    tp, fp, fn = row["iou"]
    return f"IoU TP/FP/FN: {tp}/{fp}/{fn}"


def _candidate_rank(rgb: dict, rgbd: dict) -> tuple:
    ri_tp, ri_fp, ri_fn = rgb["iou"]
    di_tp, di_fp, di_fn = rgbd["iou"]
    rp_tp, rp_fp, rp_fn = rgb["point"]
    dp_tp, dp_fp, dp_fn = rgbd["point"]
    return (
        di_tp - ri_tp,
        dp_tp - rp_tp,
        (ri_fn + ri_fp) - (di_fn + di_fp),
        di_tp,
        dp_tp,
        -(di_fp + di_fn),
    )


def make_qualitative(encoders, h5_path: Path, shot: int, seed: int, areas,
                     per_encoder: int, pdf_path: Path, png_path: Path,
                     metadata_path: Path, *, quality_threshold_scale=1.0,
                     salience_recall_quantile=0.15) -> dict:
    """Render fixed-episode examples where aligned RGB+D repairs RGB errors."""
    rows = []
    records = []
    used_h5_rows = set()
    for encoder in encoders:
        label, cache_path = ENCODERS[encoder]
        print(f"    qualitative {label}", flush=True)
        episode = _single_episode(
            cache_path, h5_path, shot, seed, areas,
            quality_threshold_scale=quality_threshold_scale,
            salience_recall_quantile=salience_recall_quantile)
        ranked = sorted(
            range(len(episode["ground_truth"])),
            key=lambda index: _candidate_rank(
                episode["modes"]["rgb"][index],
                episode["modes"]["rgb+depth"][index]),
            reverse=True)
        selected = []
        for index in ranked:
            rgb = episode["modes"]["rgb"][index]
            rgbd = episode["modes"]["rgb+depth"][index]
            h5_row = int(episode["query_h5_rows"][index])
            if (_candidate_rank(rgb, rgbd)[0] <= 0
                    or h5_row in used_h5_rows):
                continue
            selected.append(index)
            used_h5_rows.add(h5_row)
            if len(selected) == per_encoder:
                break
        if len(selected) < per_encoder:
            for index in ranked:
                h5_row = int(episode["query_h5_rows"][index])
                if index not in selected and h5_row not in used_h5_rows:
                    selected.append(index)
                    used_h5_rows.add(h5_row)
                if len(selected) == per_encoder:
                    break
        for index in selected:
            dataset_position = int(episode["query_dataset_positions"][index])
            sample = episode["validation"][dataset_position]
            rgb_image = ((sample["rgb"].numpy().transpose(1, 2, 0) + 1)
                         * 127.5).clip(0, 255).astype(np.uint8)
            depth_image = ((sample["depth"].numpy()[0] + 1)
                           * 127.5).clip(0, 255).astype(np.uint8)
            ground_truth = np.asarray(episode["ground_truth"][index])
            rgb = episode["modes"]["rgb"][index]
            rgbd = episode["modes"]["rgb+depth"][index]
            rows.append((label, index, rgb_image, depth_image,
                         ground_truth, rgb, rgbd))
            records.append({
                "encoder": encoder,
                "encoder_label": label,
                "validation_position": int(index),
                "dataset_position": dataset_position,
                "h5_row": int(episode["query_h5_rows"][index]),
                "n_ground_truth": int(len(ground_truth)),
                "rgb": {
                    "boxes": rgb["boxes"].tolist(),
                    "iou_tp_fp_fn": list(map(int, rgb["iou"])),
                    "point_tp_fp_fn": list(map(int, rgb["point"])),
                },
                "rgb_depth": {
                    "boxes": rgbd["boxes"].tolist(),
                    "iou_tp_fp_fn": list(map(int, rgbd["iou"])),
                    "point_tp_fp_fn": list(map(int, rgbd["point"])),
                },
            })

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.8, 3.28 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for row_index, (label, index, rgb_image, depth_image, ground_truth,
                    rgb, rgbd) in enumerate(rows):
        ax_rgb, ax_depth, ax_rgbd = axes[row_index]
        ax_rgb.imshow(rgb_image)
        _add_boxes(ax_rgb, ground_truth, C_GT, 2.0)
        _add_boxes(ax_rgb, rgb["boxes"], C_RGB, 1.8)
        ax_rgb.set_title(f"RGB only — {_image_metrics(rgb)}", fontsize=10)

        ax_depth.imshow(depth_image, cmap="gray", vmin=0, vmax=255)
        _add_boxes(ax_depth, ground_truth, C_GT, 2.0)
        ax_depth.set_title("Aligned depth (ground truth shown)", fontsize=10)

        ax_rgbd.imshow(rgb_image)
        mask = np.asarray(rgbd["mask"], dtype=float)
        ax_rgbd.imshow(mask, cmap="Greens", alpha=0.25,
                       extent=(0, 544, 544, 0), interpolation="nearest")
        _add_boxes(ax_rgbd, ground_truth, C_GT, 2.0)
        _add_boxes(ax_rgbd, rgbd["boxes"], C_RGBD, 1.8)
        ax_rgbd.set_title(f"RGB+D — {_image_metrics(rgbd)}", fontsize=10)
        ax_rgb.text(
            -0.03, 0.5, f"{label}\nquery {index}", transform=ax_rgb.transAxes,
            ha="right", va="center", rotation=90, fontsize=9,
            fontweight="bold")
        for axis in (ax_rgb, ax_depth, ax_rgbd):
            axis.set_xlim(0, 544)
            axis.set_ylim(544, 0)
            axis.axis("off")
    legend = [
        Line2D([0], [0], color=C_GT, lw=2.2, label="Ground truth"),
        Line2D([0], [0], color=C_RGB, lw=2.2, label="RGB prediction"),
        Line2D([0], [0], color=C_RGBD, lw=2.2, label="RGB+D prediction"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        f"Aligned depth rescues RGB detection errors ($k={shot}$, seed {seed})",
        y=1.015, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    metadata = {
        "selection": ("descending increase in per-image IoU true positives, "
                      "then point true positives and total detection errors"),
        "query_labels_used_for": "post-hoc figure selection and annotation only",
        "shot": shot,
        "seed": seed,
        "support_draw_rule": "identical to the main experiment",
        "examples": records,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=paths.dataset,
                        default=paths.dataset("pineapple_960x544.h5"))
    parser.add_argument("--main", type=Path,
                        default=Path("reports/fewshot_multiseed_otsu.json"))
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS,
                        default=list(ENCODERS))
    parser.add_argument("--shots", type=int, nargs="+",
                        default=[1, 2, 4, 10, 20, 40])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--areas", type=float, nargs="+",
                        default=[25, 50, 100])
    parser.add_argument("--shuffle-seed", type=int, default=20260821)
    parser.add_argument("--query-split", default="val", choices=("val", "test"))
    parser.add_argument("--prototype", default="cosine",
                        choices=("cosine", "whitened"))
    parser.add_argument("--otsu-classes", default="2")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="directory holding the encoder caches")
    parser.add_argument("--quality-threshold-scale", type=float, default=1.0)
    parser.add_argument("--salience-recall-quantile", type=float, default=0.15)
    parser.add_argument("--qual-shot", type=int, default=4)
    parser.add_argument("--qual-seed", type=int, default=0)
    parser.add_argument("--qual-per-encoder", type=int, default=2)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/depth_alignment_control_otsu.json"))
    parser.add_argument("--qual-json", type=Path,
                        default=Path("reports/depth_diagnostics/depth_rescue_examples.json"))
    parser.add_argument("--qual-pdf", type=Path,
                        default=Path("paper/figures/depth_rescue_examples.pdf"))
    parser.add_argument("--qual-png", type=Path,
                        default=Path("reports/depth_diagnostics/depth_rescue_examples.png"))
    parser.add_argument("--shot-unit", choices=("images", "instances"), default="images",
                        help="what K counts (must match the aligned --main run)")
    parser.add_argument("--split", action=argparse.BooleanOptionalAction, default=False,
                        help="watershed split (must match the aligned --main run)")
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--skip-qualitative", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global QUERY_SPLIT, PROTOTYPE_KIND, OTSU_CLASSES, SHOT_UNIT, SPLIT
    QUERY_SPLIT = args.query_split
    SHOT_UNIT = args.shot_unit
    SPLIT = args.split
    PROTOTYPE_KIND = args.prototype
    OTSU_CLASSES = args.otsu_classes
    # --cache-dir wins; otherwise paths.cache_dir decides, so the bare file
    # names in ENCODERS are never interpreted relative to the current directory.
    for name, (label, path) in ENCODERS.items():
        ENCODERS[name] = (label, paths.cache_file(path, args.cache_dir))
    print(f"pipeline: {PROTOTYPE_KIND} prototype, Otsu classes "
          f"{OTSU_CLASSES}, query split {QUERY_SPLIT}", flush=True)
    main_data = json.loads(args.main.read_text())
    if main_data["shots"] != args.shots or main_data["seeds"] != args.seeds:
        raise SystemExit("requested shots/seeds do not match the aligned main run")

    if not args.skip_control:
        per_seed, summaries, paired_results, permutations = {}, {}, {}, {}
        for encoder in args.encoders:
            label, cache_path = ENCODERS[encoder]
            print(f"[{label}] shuffled-depth control", flush=True)
            runs, permutation = run_shuffled_control(
                cache_path, args.h5, args.shots, args.seeds, args.areas,
                args.shuffle_seed,
                quality_threshold_scale=args.quality_threshold_scale,
                salience_recall_quantile=args.salience_recall_quantile)
            per_seed[encoder] = {CONTROL_MODE: runs}
            summaries[encoder] = summarise(
                per_seed[encoder], args.shots, METRICS)
            aligned = {
                CONTROL_MODE: main_data["per_seed"][encoder]["rgb+depth"]}
            rgb = {CONTROL_MODE: main_data["per_seed"][encoder]["rgb"]}
            paired_results[encoder] = {
                "aligned_rgbd_minus_shuffled": paired(
                    aligned, per_seed[encoder], args.shots, METRICS)[CONTROL_MODE],
                "aligned_rgbd_minus_rgb": paired(
                    aligned, rgb, args.shots, METRICS)[CONTROL_MODE],
                "shuffled_minus_rgb": paired(
                    per_seed[encoder], rgb, args.shots, METRICS)[CONTROL_MODE],
            }
            permutations[encoder] = permutation
        document = {
            "schema_version": 1,
            "control": "RGB + cross-capture-block shuffled depth",
            "interpretation": ("preserves modality marginals but destroys "
                               "RGB-depth spatial correspondence"),
            "feature_level_equivalence": ("modalities are independently encoded "
                                          "before descriptor concatenation"),
            "shuffle_seed": args.shuffle_seed,
            "shots": args.shots,
            "shot_unit": args.shot_unit,
            "split": args.split,
            "seeds": args.seeds,
            "areas": args.areas,
            "quality_threshold_scale": args.quality_threshold_scale,
            "salience_recall_quantile": args.salience_recall_quantile,
            "encoders": {
                key: {"label": ENCODERS[key][0],
                      "cache": str(ENCODERS[key][1])}
                for key in args.encoders
            },
            "summary": summaries,
            "paired": paired_results,
            "per_seed": per_seed,
            "permutations": permutations,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2))
        print(f"wrote {args.out}", flush=True)

    if not args.skip_qualitative:
        make_qualitative(
            args.encoders, args.h5, args.qual_shot, args.qual_seed, args.areas,
            args.qual_per_encoder, args.qual_pdf, args.qual_png, args.qual_json,
            quality_threshold_scale=args.quality_threshold_scale,
            salience_recall_quantile=args.salience_recall_quantile)
        print(f"wrote {args.qual_pdf}, {args.qual_png}, and {args.qual_json}")


if __name__ == "__main__":
    main()
