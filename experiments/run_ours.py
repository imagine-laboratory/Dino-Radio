"""Few-shot Otsu instance detector with support-conditioned region merging.

This experimental pipeline leaves ``odfund/episodes.py`` unchanged.  It uses
the same frozen features, support draws, and pyramid prototype, but replaces the
fixed peak boxes with:

    raw score -> per-image Otsu mask -> connected regions
              -> support-shape region merge -> corrected box -> acceptance

All geometric templates, mask-to-box corrections, mode separation, and the
candidate-quality cutoff come exclusively from the annotated support objects.
Validation boxes are used only for the final metrics.

Usage:
    python scripts/experiments/run_ours.py \
        --config configs/fewshot_multiseed_otsu.yaml
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from odfund import paths
from odfund.detector.decode import fit_otsu_instance_prior, prior_record, select_otsu_classes
from odfund.detector.metrics import evaluate_otsu_instances, support_min_dist
from odfund.detector.prototypes import (
    area_to_core, logistic_pyramid_prototype, patch_labels, pyramid_prototype,
    whitened_pyramid_prototype,
)
from odfund.encoders.backbones import MODEL_ID, MODES, RADIO_ROOT, RADIO_VERSION, descriptors
from odfund.episodes import (
    ENCODERS, SHOT_UNITS, _config_argv, draw_episode, ensure_feature_cache,
    paired, summarise,
)

METRICS = ("f1", "recall", "precision", "point_f1", "point_recall",
           "point_precision", "count_mae")




def run_encoder(cache: Path, shots, seeds, h5_path: Path, *,
                query_split="val",
                areas=(25, 50, 100), iou_threshold=0.5,
                quality_threshold_scale=1.0,
                salience_recall_quantile=None,
                modes=MODES, prototype_kind="cosine", shrinkage=0.15,
                otsu_classes="2", decoder=None, shot_unit="images",
                verbose=True) -> dict:
    """Run every support episode for one cached encoder."""
    from odfund.data.h5 import PineappleH5

    cached = torch.load(cache, weights_only=False, mmap=True)
    rtr, dtr, btr = cached["rtr"], cached["dtr"], cached["btr"]
    rva, dva, bva, grid = (cached["rva"], cached["dva"], cached["bva"],
                           cached["grid"])

    train = PineappleH5(h5_path, "train", size=544, augment=False,
                        render_box_targets=False)
    train_rows = [i for i in range(len(train))
                  if train._has_labels[train.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    train_block = np.array([block[train.indices[i]] for i in train_rows])

    # Resolve every episode first. Only the support rows they actually touch
    # are turned into descriptors, which keeps the wide adaptor readouts from
    # materialising the whole train split in float32.
    box_counts = [len(boxes) for boxes in btr]
    episodes = {(shot, seed): draw_episode(train_block, box_counts, shot, seed,
                                           shot_unit)
                for shot in shots for seed in range(seeds)}
    required = np.unique([position for picks in episodes.values()
                          for position, _ in picks])
    required_lookup = {int(position): index
                       for index, position in enumerate(required)}
    query_shape = (len(rva), grid, grid)
    output = {mode: {str(shot): [] for shot in shots} for mode in modes}
    started = time.time()

    for mode in modes:
        support_desc = descriptors(rtr[required], dtr[required], mode)
        query_desc = descriptors(rva, dva, mode).flatten(0, 2).numpy()

        for shot in shots:
            for seed in range(seeds):
                picks = episodes[(shot, seed)]
                pick = np.array([required_lookup[int(x)] for x, _ in picks])
                # Unannotated objects of a partially used image stay
                # background: the detector sees only the annotated boxes.
                support_boxes = [np.asarray(btr[int(x)])[kept]
                                 for x, kept in picks]
                min_dist = support_min_dist(support_boxes, grid)
                flat = support_desc[pick].flatten(0, 2).numpy()
                ladder = [np.concatenate([
                    patch_labels(boxes, grid, core=area_to_core(area)).ravel()
                    for boxes in support_boxes]) for area in areas]
                if prototype_kind == "whitened":
                    proto = whitened_pyramid_prototype(flat, ladder, shrinkage)
                elif prototype_kind == "logistic":
                    proto = logistic_pyramid_prototype(flat, ladder)
                else:
                    proto = pyramid_prototype(flat, ladder)
                if proto is None:
                    continue
                support_scores = list(
                    (flat @ proto).reshape(len(pick), grid, grid))
                fit_kwargs = dict(
                    quality_threshold_scale=quality_threshold_scale,
                    salience_recall_quantile=salience_recall_quantile,
                    **(decoder or {}))
                if otsu_classes == "auto":
                    _, prior, support_f1_by_classes = select_otsu_classes(
                        support_scores, support_boxes, min_dist, **fit_kwargs)
                else:
                    support_f1_by_classes = None
                    prior = fit_otsu_instance_prior(
                        support_scores, support_boxes, min_dist,
                        n_classes=int(otsu_classes), **fit_kwargs)
                query_scores = list(
                    (query_desc @ proto).reshape(query_shape))
                result = evaluate_otsu_instances(
                    query_scores, bva, prior, iou_threshold)
                result.update(seed=seed, shot=shot, min_dist=int(min_dist),
                              shot_unit=shot_unit,
                              n_support_images=len(picks),
                              n_exemplars=int(sum(len(b) for b in support_boxes)),
                              n_classes=int(prior["n_classes"]),
                              support_iou_f1_by_classes=support_f1_by_classes,
                              otsu="per-image exact threshold",
                              prior=prior_record(prior))
                output[mode][str(shot)].append(result)

            if verbose:
                rows = output[mode][str(shot)]
                classes = sorted({int(row["n_classes"]) for row in rows})
                print(f"    {mode:10s} {shot:3d}-shot  IoU "
                      f"{np.mean([row['f1'] for row in rows]):.3f}  point "
                      f"{np.mean([row['point_f1'] for row in rows]):.3f}  "
                      f"Otsu classes {classes}"
                      f"   [{time.time() - started:.0f}s]", flush=True)

        del support_desc, query_desc
        gc.collect()

    return {
        "per_seed": output,
        "grid": int(grid),
        "query_split": query_split,
        "n_val_images": len(rva),
        "n_val_boxes": int(sum(len(boxes) for boxes in bva)),
        "n_train_annotated": len(train_rows),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--h5", type=paths.dataset,
                        default=paths.dataset("pineapple_960x544.h5"))
    parser.add_argument("--encoders", nargs="+", default=["dinov2", "radio"],
                        choices=sorted(ENCODERS))
    parser.add_argument("--shots", type=int, nargs="+",
                        default=[1, 2, 4, 10, 20, 40])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--quality-threshold-scale", type=float, default=1.0,
        help=("multiply the support-optimal geometry-quality cutoff by this "
              "value; values below 1 retain more small/partial masks"))
    parser.add_argument(
        "--salience-recall-quantile", type=float, default=None,
        help=("support-object prominence quantile used as a recall fallback; "
              "e.g. 0.15 retains geometrically rejected but strong small masks"))
    parser.add_argument("--modalities", nargs="+", choices=MODES,
                        default=list(MODES))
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
    parser.add_argument("--query-split", default="val",
                        choices=("val", "test"),
                        help="split the cached query features come from; the "
                             "cache directory must not be shared between "
                             "splits")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="directory holding the encoder caches; defaults "
                             "to the paths registered in ENCODERS")
    parser.add_argument("--encoder-id", default=MODEL_ID)
    parser.add_argument("--radio-root", type=Path, default=RADIO_ROOT)
    parser.add_argument("--radio-version", default=RADIO_VERSION)
    parser.add_argument("--cache-batch", type=int, default=None)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/fewshot_multiseed_otsu.json"))
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=None)
    config_args, _ = config_parser.parse_known_args(argv)
    config_tokens = (_config_argv(parser, config_args.config)
                     if config_args.config else [])
    return parser.parse_args(
        [*config_tokens, *(argv if argv is not None else sys.argv[1:])])


def main() -> None:
    args = parse_args()
    if not 0 < args.iou_threshold <= 1:
        raise SystemExit("--iou-threshold must be in (0, 1]")
    if not 0 < args.quality_threshold_scale <= 1:
        raise SystemExit("--quality-threshold-scale must be in (0, 1]")
    if (args.salience_recall_quantile is not None
            and not 0 <= args.salience_recall_quantile <= 1):
        raise SystemExit("--salience-recall-quantile must be in [0, 1]")
    if not args.areas or any(not 0 < area <= 100 for area in args.areas):
        raise SystemExit("--areas values must be in (0, 100]")
    if args.shrinkage not in ("auto", "ledoit-wolf"):
        try:
            if not 0 <= float(args.shrinkage) < 1:
                raise ValueError
        except ValueError:
            raise SystemExit("--shrinkage must be 'auto', 'ledoit-wolf', or a value in [0, 1)")
    if args.otsu_classes != "auto":
        try:
            if int(args.otsu_classes) < 2:
                raise ValueError
        except ValueError:
            raise SystemExit("--otsu-classes must be an integer >= 2 or 'auto'")

    runs = {}
    for name in args.encoders:
        cache = ensure_feature_cache(name, args)
        print(f"\n{name}  ({ENCODERS[name][1]}, {cache})")
        runs[name] = run_encoder(
            cache, args.shots, args.seeds, args.h5, areas=args.areas,
            iou_threshold=args.iou_threshold,
            quality_threshold_scale=args.quality_threshold_scale,
            salience_recall_quantile=args.salience_recall_quantile,
            modes=args.modalities, prototype_kind=args.prototype,
            shrinkage=args.shrinkage, otsu_classes=args.otsu_classes,
            decoder=dict(split=args.split, merge=args.merge,
                         box_correction=args.box_correction,
                         acceptance=args.acceptance),
            shot_unit=args.shot_unit, query_split=args.query_split)

    document = {
        "pipeline": ("pyramid prototype + per-image exact Otsu mask + "
                     "connected regions + support-conditioned region merge"),
        "seeds": args.seeds,
        "shots": args.shots,
        "shot_unit": args.shot_unit,
        "areas": args.areas,
        "query_split": args.query_split,
        "modalities": args.modalities,
        "prototype": {
            "kind": args.prototype,
            "shrinkage": (args.shrinkage
                          if args.prototype == "whitened" else None),
        },
        "otsu_classes": {
            "requested": args.otsu_classes,
            "criterion": ("support IoU F1, smallest count on ties"
                          if args.otsu_classes == "auto" else "fixed"),
        },
        "decoder": {
            "connectivity": 8,
            "split": ("score modes separated by the median support-box side; "
                      "marker-controlled watershed within connected foreground"
                      if args.split else "none: 8-connected Otsu components"),
            "merge": ("join regions only when their union is closer to a support "
                      "activation shape than either region alone"),
            "box": ("activation bounds corrected by the nearest support object's "
                    "mask-to-box scale and centre offset"),
            "acceptance": "geometry-quality threshold selected on support IoU F1",
            "quality_threshold_scale": args.quality_threshold_scale,
            "salience_recall_quantile": args.salience_recall_quantile,
            "query_threshold": "exact Otsu threshold computed independently per image",
            "enabled": {"split": args.split, "merge": args.merge,
                        "box_correction": args.box_correction,
                        "acceptance": args.acceptance},
        },
        "matching": {
            "iou_threshold": args.iou_threshold,
            "primary": "one-to-one bipartite box matching",
            "point": "one-to-one bipartite predicted-box-centre matching",
        },
        "encoders": {
            name: {
                "label": ENCODERS[name][1], "res": ENCODERS[name][2],
                "cache": ENCODERS[name][0],
                **{key: value for key, value in runs[name].items()
                   if key != "per_seed"},
            }
            for name in runs
        },
        "summary": {
            name: summarise(runs[name]["per_seed"], args.shots, METRICS)
            for name in runs
        },
        "per_seed": {
            name: runs[name]["per_seed"] for name in runs
        },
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
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
