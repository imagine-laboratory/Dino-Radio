"""Flatten every finished run into CSV tables, one row per seed.

The result JSONs nest metrics under encoder / modality / shot / seed, which is
convenient for the paper generators and awkward for a spreadsheet.  This writes
long-format tables instead: one row per (run, encoder, modality, shot, seed),
so any subset can be pivoted without re-reading JSON.

    python analysis/export_csv.py --results-root reports/results

The results root has the layout experiments/paper.sh writes:

    ours/<dataset>/{dinov2,radio,resnet50}.json      the method, every input
    ablations/<dataset>/<condition>.json             DINOv2-B, one change each
    control/pineapple/depth_control_<encoder>.json   shuffled-depth control
    baselines/geco2/<dataset>_<rgb|depth>.json       corrected GeCo2 adapter

PET-DINO rows are not re-exported: the paper reports the submitted PET-DINO
runs unchanged, kept verbatim in reports/per_seed_csv/pet_dino_runs.csv.

In all_per_seed.csv, ``variant`` is the encoder for the method itself
("dinov2", "radio", "resnet50"), "<encoder>:<condition>" for an ablation
("dinov2:proto_cosine_c2", "dinov2:shuffled_depth"), or the baseline name.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# dataset key -> (CSV dataset name, depth source of the depth inputs, query split)
DATASETS = {
    "pineapple": ("pineapple", "depth_anything_v2", "test"),
    "apple": ("amodal_apple", "depth_anything_3", "test"),
    "phenobench": ("phenobench", "depth_anything_3", "val"),
}

METRICS = ("f1", "precision", "recall", "point_f1", "point_precision",
           "point_recall", "count_mae")
PRIOR_FIELDS = ("support_iou_f1", "support_precision", "support_recall",
                "quality_threshold", "quality_threshold_base",
                "salience_threshold", "split_cost_threshold",
                "n_support_objects", "n_support_activation_objects",
                "n_fragmented_support_objects")
PET_DINO_RUNS = Path("reports/per_seed_csv/pet_dino_runs.csv")


def write(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}  ({len(rows)} rows)")


def our_documents(root: Path):
    """-> (dataset key, condition, path) for every run of the method."""
    for key in DATASETS:
        for path in sorted((root / "ours" / key).glob("*.json")):
            yield key, "full", path
        for path in sorted((root / "ablations" / key).glob("*.json")):
            yield key, path.stem, path
        for path in sorted((root / "control" / key).glob("depth_control_*.json")):
            yield key, "shuffled_depth", path


def ours_rows(root: Path) -> list[dict]:
    rows = []
    for key, condition, path in our_documents(root):
        dataset, depth_source, split = DATASETS[key]
        document = json.loads(path.read_text())
        prototype = document.get("prototype", {})
        classes = document.get("otsu_classes", {})
        for encoder, modalities in document["per_seed"].items():
            label = document.get("encoders", {}).get(encoder, {}).get("label", encoder)
            for modality, shots in modalities.items():
                for shot, records in shots.items():
                    for record in records:
                        prior = record.get("prior", {})
                        row = {
                            "dataset": dataset,
                            "depth_source": depth_source,
                            "query_split": split,
                            "encoder": encoder,
                            "encoder_label": label,
                            "condition": condition,
                            # the control replaces the depth half of RGB+D
                            "modality": "rgb+depth" if modality == "rgb+shuffled-depth" else modality,
                            "shot": int(shot),
                            "seed": record.get("seed"),
                            "n_classes": record.get("n_classes", prior.get("n_classes")),
                            "prototype": prototype.get("kind", "cosine"),
                            "shrinkage": prototype.get("shrinkage"),
                            "otsu_classes_requested": classes.get("requested"),
                            "min_dist": record.get("min_dist"),
                            "mean_atomic_regions": record.get("mean_atomic_regions"),
                            "mean_merged_fragments": record.get("mean_merged_fragments"),
                            "mean_accepted_instances": record.get("mean_accepted_instances"),
                            "source_file": str(path),
                        }
                        row.update({m: record.get(m) for m in METRICS})
                        row.update({f: prior.get(f) for f in PRIOR_FIELDS})
                        rows.append(row)
    return rows


def geco2_rows(root: Path) -> list[dict]:
    """Corrected GeCo2 at its default operating point (box_v > 0.33 x max)."""
    rows = []
    for key, (dataset, depth_source, split) in DATASETS.items():
        for modality in ("rgb", "depth"):
            path = root / "baselines" / "geco2" / f"{key}_{modality}.json"
            if not path.exists():
                continue
            document = json.loads(path.read_text())
            for shot, records in document["per_seed"]["demo_relative"].items():
                for record in records:
                    row = {
                        "dataset": dataset,
                        "depth_source": depth_source,
                        "query_split": split,
                        "method": "geco2",
                        "method_status": ("cross-image exemplars from the support images; "
                                          "mean exemplar scaled to 80 px; box_v > 0.33 x max"),
                        "modality": modality,
                        "shot": int(shot),
                        "seed": record.get("seed"),
                        "n_support_images": record.get("n_support_images"),
                        "n_exemplars": record.get("n_exemplars"),
                        "n_predictions": record.get("n_predictions"),
                        "score_threshold": "0.33*max",
                        "source_file": str(path),
                    }
                    row.update({m: record.get(m) for m in METRICS})
                    rows.append(row)
    return rows


def variant(row: dict) -> str:
    if row["condition"] == "full":
        return row["encoder"]
    return f"{row['encoder']}:{row['condition']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=Path("reports/results"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/per_seed_csv"))
    args = parser.parse_args()

    ours = ours_rows(args.results_root)
    ours_columns = ["dataset", "depth_source", "query_split", "encoder",
                    "encoder_label", "condition", "modality", "shot", "seed",
                    "n_classes", "prototype", "shrinkage", "otsu_classes_requested",
                    *METRICS, "min_dist", "mean_atomic_regions",
                    "mean_merged_fragments", "mean_accepted_instances",
                    *PRIOR_FIELDS, "source_file"]
    write(args.out_dir / "ours_per_seed.csv", ours, ours_columns)

    with PET_DINO_RUNS.open() as handle:
        pet_dino = list(csv.DictReader(handle))
    baselines = pet_dino + geco2_rows(args.results_root)
    baseline_columns = ["dataset", "depth_source", "query_split", "method",
                        "method_status", "modality", "shot", "seed", *METRICS,
                        "n_support_images", "n_exemplars", "n_predictions",
                        "score_threshold", "source_file"]
    write(args.out_dir / "baselines_per_seed.csv", baselines, baseline_columns)

    # One table holding both, for direct comparison at identical episodes.
    combined = [{**row, "method": "ours", "variant": variant(row)} for row in ours]
    combined += [{**row, "variant": row["method"]} for row in baselines]
    write(args.out_dir / "all_per_seed.csv", combined,
          ["dataset", "depth_source", "query_split", "method", "variant",
           "modality", "shot", "seed", *METRICS, "source_file"])


if __name__ == "__main__":
    main()
