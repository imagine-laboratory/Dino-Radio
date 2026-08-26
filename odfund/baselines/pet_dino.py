"""Run PET-DINO Visual-G on the shared pineapple few-shot episodes.

This script is meant to run inside the PET-DINO environment.  It uses every
box in every selected support image, lets the official inferencer aggregate
the resulting category embeddings, and applies the released demo's fixed 0.3
score cutoff.  Query annotations are read only after inference for metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
from odfund.baselines.common import (
    evaluate_predictions, load_jsonl, load_manifest, summarise,
    write_json_atomic, xyxy_to_cxcywh,
)


def _build_inferencer(pet_root: Path, config: Path, checkpoint: Path,
                      bert: Path, device: str):
    sys.path.insert(0, str(pet_root))
    os.chdir(pet_root)
    from mmengine.config import Config
    from mmdet.apis import DetInferencer

    cfg = Config.fromfile(str(config))
    # The full PET-DINO checkpoint supplies model weights.  Removing these two
    # training-only initializers avoids unrelated Objects365/Swin downloads.
    cfg.model.backbone.init_cfg = None
    cfg.model.language_model.name = str(bert)
    cfg.model.memory_bank = {}
    return DetInferencer(model=cfg, weights=str(checkpoint), device=device,
                         palette="none", show_progress=False)


def _support_odvg(path: Path, support_rows: list[dict], class_name: str) -> None:
    written = 0
    with path.open("w") as handle:
        for row in support_rows:
            instances = [
                {"bbox": box, "label": 0, "category": class_name}
                for box in row["boxes_xyxy_px"]
            ]
            # An annotated source frame can become empty after the fixed
            # square crop removes every partially visible object. Such a crop
            # supplies no visual exemplar, and PET-DINO's official transform
            # cannot represent an empty prompt-box tensor.
            if not instances:
                continue
            value = {
                "filename": row["image"],
                "height": row["height"], "width": row["width"],
                "detection": {"instances": instances},
            }
            handle.write(json.dumps(value) + "\n")
            written += 1
    if written == 0:
        raise ValueError("PET-DINO episode has no visible support boxes")


def _extract_episode_embedding(inferencer, support_rows: list[dict],
                               work_dir: Path, class_name: str) -> Path:
    annotation = work_dir / "support.odvg.jsonl"
    embedding_dir = work_dir / "embedding"
    _support_odvg(annotation, support_rows, class_name)
    inferencer(
        "", prompt_type="Visual", input_od_json=str(annotation),
        extract_visual_embedding=True, out_dir=str(embedding_dir),
        batch_size=1, no_save_vis=True, no_save_pred=True)
    path = embedding_dir / "0.pt"
    if not path.exists():
        raise RuntimeError(f"PET-DINO did not create the {class_name} embedding")
    return path


def _predict(inferencer, query: dict, embedding: Path,
             score_threshold: float, class_name: str) -> dict:
    result = inferencer(
        query["image"], prompt_type="Visual", texts=class_name,
        prompt_bboxes=[], prompt_bboxes_labels=[],
        prompt_visual_embedding_path=str(embedding),
        align_trex_format=True, batch_size=1,
        no_save_vis=True, no_save_pred=True)
    if len(result) != 1:
        raise RuntimeError(f"expected one PET-DINO result, got {len(result)}")
    raw = result[0]
    boxes = np.asarray(raw["boxes"], dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(raw["scores"], dtype=np.float32)
    labels = np.asarray(raw["labels"], dtype=np.int64)
    keep = (scores >= score_threshold) & (labels == 0)
    boxes = boxes[keep]
    boxes[:, [0, 2]] /= float(query["width"])
    boxes[:, [1, 3]] /= float(query["height"])
    boxes = xyxy_to_cxcywh(boxes).clip(0, 1)
    return {
        "h5_index": int(query["h5_index"]),
        "boxes_cxcywh_norm": boxes.tolist(),
        "scores": scores[keep].tolist(),
    }


def run(args: argparse.Namespace) -> dict:
    manifest = load_manifest(args.manifest)
    modality = manifest.get("modality", "rgb")
    class_name = manifest.get("class_name", "pineapple")
    for path, label in ((args.pet_root, "PET-DINO repository"),
                        (args.config, "PET-DINO config"),
                        (args.checkpoint, "PET-DINO checkpoint"),
                        (args.bert, "BERT model")):
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")
    inferencer = _build_inferencer(
        args.pet_root.resolve(), args.config.resolve(),
        args.checkpoint.resolve(), args.bert.resolve(), args.device)

    prediction_dir = args.work_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    per_seed = {modality: {str(s): [] for s in manifest["shots"]}}
    episodes = manifest["episodes"]
    if args.max_episodes is not None:
        episodes = episodes[:args.max_episodes]

    for episode_number, episode in enumerate(episodes, 1):
        started = time.time()
        prediction_file = prediction_dir / f"{episode['id']}.jsonl"
        predictions = load_jsonl(prediction_file)
        complete_indices = {int(row["h5_index"]) for row in predictions}
        remaining = [q for q in manifest["queries"]
                     if int(q["h5_index"]) not in complete_indices]
        if args.max_queries is not None:
            remaining = remaining[:args.max_queries]
        if remaining:
            support = [manifest["support"][i]
                       for i in episode["support_indices"]]
            with tempfile.TemporaryDirectory(
                    prefix=f"pet_dino_{episode['id']}_",
                    dir=str(args.work_dir)) as temporary:
                embedding = _extract_episode_embedding(
                    inferencer, support, Path(temporary), class_name)
                with prediction_file.open("a") as handle:
                    for query_number, query in enumerate(remaining, 1):
                        row = _predict(inferencer, query, embedding,
                                       args.score_threshold, class_name)
                        handle.write(json.dumps(row) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        print(f"PET-DINO {episode['id']} query "
                              f"{query_number}/{len(remaining)}", flush=True)

        predictions = load_jsonl(prediction_file)
        if len({int(x["h5_index"]) for x in predictions}) == len(manifest["queries"]):
            result = evaluate_predictions(
                predictions, manifest["queries"], args.iou_threshold)
            result.update(seed=episode["seed"], shot=episode["shot"],
                          n_support_images=episode["shot"],
                          n_exemplars=episode["n_exemplars"],
                          score_threshold=args.score_threshold)
            per_seed[modality][str(episode["shot"])].append(result)
            print(f"PET-DINO {episode['id']}: IoU F1 {result['f1']:.3f}, "
                  f"point F1 {result['point_f1']:.3f}, "
                  f"MAE {result['count_mae']:.3f} "
                  f"[{time.time() - started:.0f}s]", flush=True)

    # Include completed episodes from earlier invocations in the final report.
    seen = {(row["shot"], row["seed"])
            for rows in per_seed[modality].values() for row in rows}
    for episode in manifest["episodes"]:
        key = (episode["shot"], episode["seed"])
        if key in seen:
            continue
        predictions = load_jsonl(prediction_dir / f"{episode['id']}.jsonl")
        if len({int(x["h5_index"]) for x in predictions}) != len(manifest["queries"]):
            continue
        result = evaluate_predictions(
            predictions, manifest["queries"], args.iou_threshold)
        result.update(seed=episode["seed"], shot=episode["shot"],
                      n_support_images=episode["shot"],
                      n_exemplars=episode["n_exemplars"],
                      score_threshold=args.score_threshold)
        per_seed[modality][str(episode["shot"])].append(result)

    for rows in per_seed[modality].values():
        rows.sort(key=lambda row: row["seed"])
    completed_shots = [s for s in manifest["shots"]
                       if per_seed[modality][str(s)]]
    report = {
        "method": "PET-DINO Visual-G",
        "method_status": "official cross-image visual-prompt inference",
        "input_modality": modality,
        "native_input_support": modality == "rgb",
        "depth_adapter": (None if modality == "rgb" else
                          "per-image normalized depth repeated to three channels"),
        "class_name": class_name,
        "checkpoint": str(args.checkpoint.resolve()),
        "official_repository_commit": args.repository_commit,
        "manifest": str(args.manifest.resolve()),
        "score_filter": f"absolute score >= {args.score_threshold}",
        "postprocessing": "no added NMS; PET-DINO native predictions",
        "iou_threshold": args.iou_threshold,
        "summary": summarise(per_seed, completed_shots) if completed_shots else {},
        "per_seed": per_seed,
    }
    write_json_atomic(args.out, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pet-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bert", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--repository-commit", default="unknown")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-queries", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    namespace = parse_args()
    namespace.work_dir.mkdir(parents=True, exist_ok=True)
    run(namespace)
