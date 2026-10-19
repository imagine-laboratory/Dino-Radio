"""Run the support-conditioned Otsu detector on AmodalAppleSize RGB-D.

This is the external-dataset counterpart of ``experiments/run_ours.py``.
It keeps the detector unchanged while using the dataset's official train split
for support and official test split for evaluation.  Support images are drawn
from distinct source photographs, preventing multiple 1300x1300 crops from the
same capture from counting as independent shots.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import h5py
from odfund import paths
import numpy as np
import torch
import torch.nn.functional as F

from odfund.detector.decode import fit_otsu_instance_prior, select_otsu_classes
from odfund.detector.metrics import evaluate_otsu_instances, support_min_dist
from odfund.detector.prototypes import (
    area_to_core, logistic_pyramid_prototype, patch_labels, pyramid_prototype,
    whitened_pyramid_prototype,
)
from odfund.encoders.backbones import MODES, build_feature_cache
from odfund.episodes import (
    ENCODERS, SHOT_UNITS, _config_argv, draw_episode, paired, summarise,
)
from odfund.detector.decode import prior_record


METRICS = ("f1", "recall", "precision", "point_f1", "point_recall",
           "point_precision", "count_mae")


def _descriptors(rgb: torch.Tensor, depth: torch.Tensor, mode: str) -> torch.Tensor:
    rgb = F.normalize(rgb.float(), dim=-1)
    depth = F.normalize(depth.float(), dim=-1)
    if mode == "rgb":
        return rgb
    if mode == "depth":
        return depth
    return F.normalize(torch.cat((rgb, depth), dim=-1), dim=-1)


def _ensure_cache(name: str, args: argparse.Namespace) -> Path:
    cache = args.cache_dir / f"amodal_apple_544_{name}.pt"
    if cache.exists():
        return cache
    _, _label, resolution, encoder, adaptor, default_batch = ENCODERS[name]
    batch = args.cache_batch if args.cache_batch is not None else default_batch
    return build_feature_cache(
        args.h5, cache, encoder=encoder, encoder_id=args.encoder_id,
        radio_root=args.radio_root, radio_version=args.radio_version,
        radio_adaptor=adaptor, res=resolution, batch=batch,
        query_split="test", dataset_size=544)


def run_encoder(cache: Path, args: argparse.Namespace) -> dict:
    from odfund.data.h5 import PineappleH5

    cached = torch.load(cache, map_location="cpu", weights_only=False, mmap=True)
    rtr, dtr = cached["rtr"], cached["dtr"]
    rquery, dquery = cached["rva"], cached["dva"]
    grid = int(cached["grid"])

    train = PineappleH5(args.h5, "train", size=544, augment=False,
                        render_box_targets=False)
    query_split = cached.get("metadata", {}).get("query_split", "test")
    query = PineappleH5(args.h5, query_split, size=544, augment=False,
                        render_box_targets=False)
    train_rows = [index for index in range(len(train))
                  if train._has_labels[train.indices[index]] and
                  train._box_count[train.indices[index]] > 0]
    query_rows = [index for index in range(len(query))
                  if query._has_labels[query.indices[index]]]
    with h5py.File(args.h5, "r") as h5:
        all_blocks = h5["block"][:]
        box_key = "modal_boxes" if args.target_boxes == "modal" else "boxes"
        starts, counts = h5["box_start"][:], h5["box_count"][:]

        def boxes_for(dataset, rows):
            result = []
            for local_index in rows:
                h5_row = int(dataset.indices[local_index])
                start, count = int(starts[h5_row]), int(counts[h5_row])
                result.append(np.asarray(
                    h5[box_key][start:start + count], dtype=np.float32))
            return result

        btr = boxes_for(train, train_rows)
        bquery = boxes_for(query, query_rows)
    if len(btr) != len(rtr) or len(bquery) != len(rquery):
        raise RuntimeError(
            f"cache/dataset row mismatch: train {len(rtr)} != {len(btr)}, "
            f"query {len(rquery)} != {len(bquery)}")
    train_blocks = np.asarray([
        all_blocks[train.indices[index]] for index in train_rows
    ])
    unique = np.unique(train_blocks)
    if args.shot_unit == "images" and max(args.shots) > len(unique):
        raise ValueError(f"requested {max(args.shots)} shots, only {len(unique)} captures")
    box_counts = [len(boxes) for boxes in btr]
    episodes = {(shot, seed): draw_episode(train_blocks, box_counts, shot, seed,
                                           args.shot_unit)
                for shot in args.shots for seed in range(args.seeds)}
    required = np.unique([position for picks in episodes.values()
                          for position, _ in picks])
    required_lookup = {int(position): index
                       for index, position in enumerate(required)}
    output = {mode: {str(shot): [] for shot in args.shots}
              for mode in args.modalities}
    started = time.time()

    for mode in args.modalities:
        print(f"  modality {mode}", flush=True)
        support_desc = _descriptors(rtr[required], dtr[required], mode)
        query_desc = _descriptors(rquery, dquery, mode).flatten(0, 2).numpy()
        query_shape = (len(rquery), grid, grid)

        for shot in args.shots:
            for seed in range(args.seeds):
                picks = episodes[(shot, seed)]
                pick = np.asarray([required_lookup[int(x)] for x, _ in picks])
                support_boxes = [np.asarray(btr[int(x)])[kept] for x, kept in picks]
                min_dist = support_min_dist(support_boxes, grid)
                flat = support_desc[pick].flatten(0, 2).numpy()
                ladder = [np.concatenate([
                    patch_labels(boxes, grid, core=area_to_core(area)).ravel()
                    for boxes in support_boxes]) for area in args.areas]
                if args.prototype == "whitened":
                    prototype = whitened_pyramid_prototype(
                        flat, ladder, args.shrinkage)
                elif args.prototype == "logistic":
                    prototype = logistic_pyramid_prototype(flat, ladder)
                else:
                    prototype = pyramid_prototype(flat, ladder)
                if prototype is None:
                    continue
                support_scores = list(
                    (flat @ prototype).reshape(len(pick), grid, grid))
                fit_kwargs = dict(
                    quality_threshold_scale=args.quality_threshold_scale,
                    salience_recall_quantile=args.salience_recall_quantile,
                    split=args.split, merge=args.merge,
                    box_correction=args.box_correction,
                    acceptance=args.acceptance)
                if args.otsu_classes == "auto":
                    _, prior, support_f1_by_classes = select_otsu_classes(
                        support_scores, support_boxes, min_dist, **fit_kwargs)
                else:
                    support_f1_by_classes = None
                    prior = fit_otsu_instance_prior(
                        support_scores, support_boxes, min_dist,
                        n_classes=int(args.otsu_classes), **fit_kwargs)
                query_scores = list(
                    (query_desc @ prototype).reshape(query_shape))
                result = evaluate_otsu_instances(
                    query_scores, bquery, prior, args.iou_threshold)
                result.update(
                    seed=seed, shot=shot, min_dist=int(min_dist),
                    shot_unit=args.shot_unit,
                    n_support_images=len(picks),
                    n_exemplars=int(sum(len(x) for x in support_boxes)),
                    n_classes=int(prior["n_classes"]),
                    support_iou_f1_by_classes=support_f1_by_classes,
                    prior=prior_record(prior))
                output[mode][str(shot)].append(result)

            rows = output[mode][str(shot)]
            classes = sorted({int(row["n_classes"]) for row in rows})
            print(f"    k={shot}: IoU F1 "
                  f"{np.mean([row['f1'] for row in rows]):.3f}, point F1 "
                  f"{np.mean([row['point_f1'] for row in rows]):.3f}, "
                  f"Otsu classes {classes} "
                  f"[{time.time() - started:.0f}s]", flush=True)
        del support_desc, query_desc
        gc.collect()

    return {
        "per_seed": output,
        "grid": grid,
        "n_train_images": len(rtr),
        "n_test_images": len(rquery),
        "n_train_boxes": int(sum(len(x) for x in btr)),
        "n_test_boxes": int(sum(len(x) for x in bquery)),
        "n_train_source_captures": int(len(np.unique(train_blocks))),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--h5", type=paths.dataset, required=False)
    parser.add_argument("--cache-dir", type=Path, required=False)
    parser.add_argument("--encoders", nargs="+", choices=sorted(ENCODERS),
                        default=["dinov2", "radio"])
    parser.add_argument("--shots", nargs="+", type=int,
                        default=[1, 2, 4, 10, 20, 40])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--areas", nargs="+", type=float, default=[25, 50, 100])
    parser.add_argument("--target-boxes", choices=("amodal", "modal"),
                        default="amodal")
    parser.add_argument("--modalities", nargs="+", choices=MODES,
                        default=list(MODES))
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--quality-threshold-scale", type=float, default=1.0)
    parser.add_argument("--salience-recall-quantile", type=float, default=0.15)
    parser.add_argument("--prototype", choices=("cosine", "whitened", "logistic"),
                        default="cosine",
                        help="whitened replaces the cosine margin with the "
                             "support Fisher direction; logistic is the "
                             "linear-probe control")
    parser.add_argument("--shot-unit", choices=SHOT_UNITS, default="images",
                        help="what K counts: support images (published) or "
                             "annotated object instances")
    parser.add_argument("--split", action=argparse.BooleanOptionalAction, default=False,
                        help="watershed split of connected foreground (not part of the "
                             "method; --split for the decoder ablation)")
    parser.add_argument("--no-merge", dest="merge", action="store_false",
                        help="ablation: no support-shape fragment merge")
    parser.add_argument("--no-box-correction", dest="box_correction",
                        action="store_false",
                        help="ablation: use the raw activation box")
    parser.add_argument("--acceptance", choices=("full", "quality", "none"),
                        default="full",
                        help="ablation: candidate filter (full = geometry "
                             "quality or salience fallback)")
    parser.add_argument("--shrinkage", default="auto",
                        help="identity weight when shrinking the support "
                             "token covariance; 'auto' scales it by the "
                             "token-to-dimension ratio")
    parser.add_argument("--otsu-classes", default="2",
                        help="number of Otsu classes, or 'auto' to select it "
                             "on support IoU F1")
    parser.add_argument("--encoder-id", default="facebook/dinov2-with-registers-base")
    parser.add_argument("--radio-root", type=Path,
                        default=paths.path("radio_root"))
    parser.add_argument("--radio-version",
                        default=paths.get("radio_checkpoint"))
    parser.add_argument("--cache-batch", type=int, default=None)
    parser.add_argument("--out", type=Path, required=False)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_args, _ = config_parser.parse_known_args(argv)
    tokens = _config_argv(parser, config_args.config) if config_args.config else []
    args = parser.parse_args([*tokens, *(argv if argv is not None else sys.argv[1:])])
    for field in ("h5", "cache_dir", "out"):
        if getattr(args, field) is None:
            parser.error(f"--{field.replace('_', '-')} is required")
    if args.shrinkage not in ("auto", "ledoit-wolf"):
        try:
            if not 0 <= float(args.shrinkage) < 1:
                raise ValueError
        except ValueError:
            parser.error("--shrinkage must be 'auto', 'ledoit-wolf', or a value in [0, 1)")
    if args.otsu_classes != "auto":
        try:
            if int(args.otsu_classes) < 2:
                raise ValueError
        except ValueError:
            parser.error("--otsu-classes must be an integer >= 2 or 'auto'")
    return args


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.h5, "r") as h5:
        dataset_preprocessing = {
            "h5": str(args.h5.resolve()),
            "content_crop_source_pixels": str(
                h5.attrs.get("content_crop_source_pixels", "none")),
            "rgb_resize": str(h5.attrs.get("rgb_resize", "unknown")),
            "depth_resize": str(h5.attrs.get("depth_resize", "unknown")),
            "h5_primary_target_boxes": str(
                h5.attrs.get("target_boxes", "unknown")),
            "target_boxes": (
                "visible/modal polygon bounds" if args.target_boxes == "modal"
                else str(h5.attrs.get("target_boxes", "unknown"))),
        }
    runs = {}
    for name in args.encoders:
        cache = _ensure_cache(name, args)
        print(f"\n{name}: {cache}", flush=True)
        runs[name] = run_encoder(cache, args)

    document = {
        "dataset": "AmodalAppleSize_RGB-D annotated Fuji subset",
        "dataset_doi": "10.34810/DATA916",
        "dataset_preprocessing": dataset_preprocessing,
        "target_annotation": args.target_boxes,
        "target": dataset_preprocessing["target_boxes"],
        "pipeline": "support-conditioned Otsu instance detector",
        "prototype": {
            "kind": args.prototype,
            "shrinkage": (args.shrinkage
                          if args.prototype == "whitened" else None),
        },
        "decoder_enabled": {"split": args.split, "merge": args.merge,
                            "box_correction": args.box_correction,
                            "acceptance": args.acceptance},
        "otsu_classes": {
            "requested": args.otsu_classes,
            "criterion": ("support IoU F1, smallest count on ties"
                          if args.otsu_classes == "auto" else "fixed"),
        },
        "support_split": "official train",
        "query_split": "official test",
        "validation_tuning": False,
        "selection": "one crop from each sampled source photograph",
        "shots": args.shots,
        "shot_unit": args.shot_unit,
        "seeds": args.seeds,
        "areas": args.areas,
        "modalities": args.modalities,
        "encoders": {
            name: {"label": ENCODERS[name][1], "resolution": ENCODERS[name][2],
                   **{key: value for key, value in run.items()
                      if key != "per_seed"}}
            for name, run in runs.items()
        },
        "summary": {
            name: summarise(run["per_seed"], args.shots, METRICS)
            for name, run in runs.items()
        },
        "per_seed": {name: run["per_seed"] for name, run in runs.items()},
    }
    names = list(runs)
    document["paired"] = {
        f"{left}_vs_{right}": paired(
            runs[left]["per_seed"], runs[right]["per_seed"],
            args.shots, METRICS)
        for index, left in enumerate(names) for right in names[index + 1:]
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
