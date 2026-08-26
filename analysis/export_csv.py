"""Flatten every finished run into CSV tables, one row per seed.

The result JSONs nest metrics under encoder / modality / shot / seed, which is
convenient for the paper generators and awkward for a spreadsheet.  This writes
long-format tables instead: one row per (run, encoder, modality, shot, seed),
so any subset can be pivoted without re-reading JSON.

    python analysis/export_csv.py --out-dir reports/per_seed_csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

# (dataset, depth source, query split, glob) for our own runs
OURS = [
    ("pineapple", "depth_anything_v2", "test",
     "reports/fewshot_multiseed_otsu_test*.json"),
    ("amodal_apple", "sensor", "test",
     "reports/amodal_apple_cropped_5seed/ours_otsu_whitened*.json"),
    ("amodal_apple", "depth_anything_3", "test",
     "reports/amodal_apple_cropped_5seed/ours_otsu_da3*.json"),
    ("phenobench", "depth_anything_3", "val",
     "reports/phenobench_otsu*.json"),
]

# (dataset, depth source, query split, directory) for the external baselines
BASELINES = [
    ("pineapple", "depth_anything_v2", "test", "reports/fewshot_sota_test_rgb"),
    ("pineapple", "depth_anything_v2", "test", "reports/fewshot_sota_test_depth"),
    ("pineapple", "depth_anything_v2", "val", "reports/fewshot_sota"),
    ("pineapple", "depth_anything_v2", "val", "reports/fewshot_sota_depth"),
    ("amodal_apple", "sensor", "test", "reports/amodal_apple_cropped_5seed/sota/rgb"),
    ("amodal_apple", "sensor", "test", "reports/amodal_apple_cropped_5seed/sota/depth"),
    ("amodal_apple", "depth_anything_3", "test", "reports/amodal_apple_da3_depth"),
    ("phenobench", "depth_anything_3", "val", "reports/phenobench_sota_rgb"),
    ("phenobench", "depth_anything_3", "val", "reports/phenobench_sota_depth"),
]

METRICS = ("f1", "precision", "recall", "point_f1", "point_precision",
           "point_recall", "count_mae")
PRIOR_FIELDS = ("support_iou_f1", "support_precision", "support_recall",
                "quality_threshold", "quality_threshold_base",
                "salience_threshold", "split_cost_threshold",
                "n_support_objects", "n_support_activation_objects",
                "n_fragmented_support_objects")


def write(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}  ({len(rows)} rows)")


def ours_rows() -> list[dict]:
    rows = []
    for dataset, depth_source, split, pattern in OURS:
        for path in sorted(glob.glob(pattern)):
            document = json.loads(Path(path).read_text())
            prototype = document.get("prototype", {})
            classes = document.get("otsu_classes", {})
            for encoder, modalities in document["per_seed"].items():
                label = document["encoders"][encoder].get("label", encoder)
                for modality, shots in modalities.items():
                    for shot, records in shots.items():
                        for record in records:
                            prior = record.get("prior", {})
                            row = {
                                "dataset": dataset,
                                "depth_source": depth_source,
                                # Some documents record this as "official test";
                                # normalise so every row is comparable.
                                "query_split": ("test" if "test" in
                                                str(document.get("query_split", split))
                                                else "val"),
                                "encoder": encoder,
                                "encoder_label": label,
                                "modality": modality,
                                "shot": int(shot),
                                "seed": record.get("seed"),
                                "n_classes": record.get(
                                    "n_classes", prior.get("n_classes")),
                                "prototype": prototype.get("kind", "cosine"),
                                "shrinkage": prototype.get("shrinkage"),
                                "otsu_classes_requested": classes.get("requested"),
                                "min_dist": record.get("min_dist"),
                                "mean_atomic_regions": record.get("mean_atomic_regions"),
                                "mean_merged_fragments": record.get("mean_merged_fragments"),
                                "mean_accepted_instances": record.get("mean_accepted_instances"),
                                "source_file": path,
                            }
                            row.update({m: record.get(m) for m in METRICS})
                            row.update({f: prior.get(f) for f in PRIOR_FIELDS})
                            rows.append(row)
    return rows


def baseline_rows() -> tuple[list[dict], list[dict]]:
    per_seed, per_query = [], []
    for dataset, depth_source, split, directory in BASELINES:
        base = Path(directory)
        for method in ("pet_dino", "geco2"):
            summary_path = base / f"{method}.json"
            if not summary_path.exists():
                continue
            document = json.loads(summary_path.read_text())
            for modality, shots in document["per_seed"].items():
                for shot, records in shots.items():
                    for record in records:
                        row = {
                            "dataset": dataset,
                            "depth_source": depth_source,
                            "query_split": split,
                            "method": method,
                            "method_status": document.get("method_status"),
                            "modality": modality,
                            "shot": int(shot),
                            "seed": record.get("seed"),
                            "n_support_images": record.get("n_support_images"),
                            "n_exemplars": record.get("n_exemplars"),
                            "n_predictions": record.get("n_predictions"),
                            "score_threshold": record.get("score_threshold"),
                            "source_file": str(summary_path),
                        }
                        row.update({m: record.get(m) for m in METRICS})
                        per_seed.append(row)

            # The raw per-query predictions, one row per query image.
            manifest_path = base / "paired_episodes.json"
            ground_truth = {}
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                ground_truth = {int(q["h5_index"]): len(q["boxes_cxcywh_norm"])
                                for q in manifest["queries"]}
            for episode_file in sorted((base / method / "predictions").glob("*.jsonl")):
                name = episode_file.stem            # k04_seed02
                shot = int(name.split("_")[0][1:])
                seed = int(name.split("seed")[1])
                for line in episode_file.read_text().splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    index = int(entry["h5_index"])
                    per_query.append({
                        "dataset": dataset, "depth_source": depth_source,
                        "query_split": split, "method": method,
                        "modality": base.name.split("_")[-1]
                        if base.name.split("_")[-1] in ("rgb", "depth")
                        else document.get("input_modality", "rgb"),
                        "episode": name, "shot": shot, "seed": seed,
                        "query_h5_index": index,
                        "n_predictions": len(entry.get("boxes_cxcywh_norm", [])),
                        "n_ground_truth": ground_truth.get(index),
                        "max_score": max(entry.get("scores") or [float("nan")]),
                        "source_file": str(episode_file),
                    })
    return per_seed, per_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=Path("reports/per_seed_csv"))
    parser.add_argument("--skip-per-query", action="store_true")
    args = parser.parse_args()

    ours = ours_rows()
    ours_columns = ["dataset", "depth_source", "query_split", "encoder",
                    "encoder_label", "modality", "shot", "seed", "n_classes",
                    "prototype", "shrinkage", "otsu_classes_requested",
                    *METRICS, "min_dist", "mean_atomic_regions",
                    "mean_merged_fragments", "mean_accepted_instances",
                    *PRIOR_FIELDS, "source_file"]
    write(args.out_dir / "ours_per_seed.csv", ours, ours_columns)

    per_seed, per_query = baseline_rows()
    baseline_columns = ["dataset", "depth_source", "query_split", "method",
                        "method_status", "modality", "shot", "seed", *METRICS,
                        "n_support_images", "n_exemplars", "n_predictions",
                        "score_threshold", "source_file"]
    write(args.out_dir / "baselines_per_seed.csv", per_seed, baseline_columns)

    # One table holding both, for direct comparison at identical episodes.
    combined = []
    for row in ours:
        combined.append({**row, "method": "ours",
                         "variant": f"{row['encoder']}"})
    for row in per_seed:
        combined.append({**row, "variant": row["method"]})
    write(args.out_dir / "all_per_seed.csv", combined,
          ["dataset", "depth_source", "query_split", "method", "variant",
           "modality", "shot", "seed", *METRICS, "source_file"])

    if not args.skip_per_query:
        write(args.out_dir / "baselines_per_query.csv", per_query,
              ["dataset", "depth_source", "query_split", "method", "modality",
               "episode", "shot", "seed", "query_h5_index", "n_predictions",
               "n_ground_truth", "max_score", "source_file"])


if __name__ == "__main__":
    main()
