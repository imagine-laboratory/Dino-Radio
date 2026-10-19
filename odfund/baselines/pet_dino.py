"""Run PET-DINO Visual-G on the shared paired episodes.

This script is meant to run inside the PET-DINO environment.  The episode's
annotated support boxes -- every box of a support image, or the subset a
K-instance episode keeps -- become visual prompts, and the official inferencer
aggregates them into one category embedding.  Query annotations are read only
after inference, for metrics.

PET-DINO returns up to ``max_per_img`` scored boxes; the top 100 are kept, so
the report can give, besides the released demo's fixed 0.3 cutoff, the same
operating points as the other baselines: the cutoff maximising IoU F1 on the
episode's support images, that cutoff cross-fitted (each support image scored
with an embedding from the other support images), the best cutoff on the
queries (an upper bound), and AP50.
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

from odfund.baselines.common import (
    best_cutoff, evaluate_predictions, load_jsonl, load_manifest, summarise,
    write_json_atomic, xyxy_to_cxcywh,
)
from odfund.detector.geometry import average_precision

TOP_K = 100
DEFAULT_CUTOFF = 0.3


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


def _support_odvg(path: Path, rows: list[dict], kept: list[list[int]],
                  class_name: str) -> int:
    """Write the annotated support boxes as ODVG; returns the box count."""
    written = 0
    with path.open("w") as handle:
        for row, keep in zip(rows, kept):
            boxes = np.asarray(row["boxes_xyxy_px"], np.float32).reshape(-1, 4)[
                np.asarray(keep, dtype=np.int64)]
            # PET-DINO's transform cannot represent an empty prompt-box tensor.
            if not len(boxes):
                continue
            handle.write(json.dumps({
                "filename": row["image"],
                "height": row["height"], "width": row["width"],
                "detection": {"instances": [
                    {"bbox": box.tolist(), "label": 0, "category": class_name}
                    for box in boxes]},
            }) + "\n")
            written += len(boxes)
    return written


def _embedding(inferencer, rows, kept, work_dir: Path, class_name: str) -> Path:
    annotation = work_dir / "support.odvg.jsonl"
    if not _support_odvg(annotation, rows, kept, class_name):
        raise ValueError("PET-DINO episode has no visible support boxes")
    embedding_dir = work_dir / "embedding"
    inferencer(
        "", prompt_type="Visual", input_od_json=str(annotation),
        extract_visual_embedding=True, out_dir=str(embedding_dir),
        batch_size=1, no_save_vis=True, no_save_pred=True)
    path = embedding_dir / "0.pt"
    if not path.exists():
        raise RuntimeError(f"PET-DINO did not create the {class_name} embedding")
    return path


def _predict(inferencer, row: dict, embedding: Path, class_name: str) -> dict:
    """Top-100 scored boxes for one image, normalised cxcywh."""
    result = inferencer(
        row["image"], prompt_type="Visual", texts=class_name,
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
    keep = labels == 0
    boxes, scores = boxes[keep], scores[keep]
    order = np.argsort(-scores, kind="mergesort")[:TOP_K]
    boxes, scores = boxes[order], scores[order]
    boxes[:, [0, 2]] /= float(row["width"])
    boxes[:, [1, 3]] /= float(row["height"])
    return {"h5_index": int(row["h5_index"]),
            "boxes_cxcywh_norm": xyxy_to_cxcywh(boxes.clip(0, 1)).tolist(),
            "scores": scores.tolist()}


def _scored(prediction: dict) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(prediction["boxes_cxcywh_norm"], np.float32).reshape(-1, 4),
            np.asarray(prediction["scores"], np.float32))


def _episode(inferencer, manifest: dict, episode: dict, args) -> dict:
    """All predictions one episode needs, cached so a rerun resumes."""
    class_name = manifest.get("class_name", "pineapple")
    rows = [manifest["support"][i] for i in episode["support_indices"]]
    kept = episode.get("support_boxes_kept") or [
        list(range(len(r["boxes_cxcywh_norm"]))) for r in rows]
    done = args.work_dir / "episodes" / f"{episode['id']}.json"
    if done.exists():
        return json.loads(done.read_text())
    query_file = args.work_dir / "predictions" / f"{episode['id']}.jsonl"
    query_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(args.work_dir)) as temporary:
        embedding = _embedding(inferencer, rows, kept, Path(temporary), class_name)
        predicted = {int(r["h5_index"]) for r in load_jsonl(query_file)}
        with query_file.open("a") as handle:
            for query in manifest["queries"]:
                if int(query["h5_index"]) in predicted:
                    continue
                handle.write(json.dumps(_predict(
                    inferencer, query, embedding, class_name)) + "\n")
                handle.flush()
        support = [_predict(inferencer, r, embedding, class_name) for r in rows]
    held_out = []
    if len(rows) >= 2:
        for i, row in enumerate(rows):
            others = [r for j, r in enumerate(rows) if j != i]
            other_kept = [k for j, k in enumerate(kept) if j != i]
            with tempfile.TemporaryDirectory(dir=str(args.work_dir)) as temporary:
                try:
                    embedding = _embedding(inferencer, others, other_kept,
                                           Path(temporary), class_name)
                except ValueError:
                    held_out = []
                    break
                held_out.append(_predict(inferencer, row, embedding, class_name))
    record = {"support": support, "held_out": held_out,
              "kept": [list(map(int, k)) for k in kept]}
    done.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(done, record)
    return record


def run(args: argparse.Namespace) -> dict:
    manifest = load_manifest(args.manifest)
    for path, label in ((args.pet_root, "PET-DINO repository"),
                        (args.config, "PET-DINO config"),
                        (args.checkpoint, "PET-DINO checkpoint"),
                        (args.bert, "BERT model")):
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")
    inferencer = _build_inferencer(
        args.pet_root.resolve(), args.config.resolve(),
        args.checkpoint.resolve(), args.bert.resolve(), args.device)

    queries = manifest["queries"]
    query_truth = [np.asarray(q["boxes_cxcywh_norm"], np.float32).reshape(-1, 4)
                   for q in queries]
    variants = ("default_cutoff", "support_cutoff", "crossfit_cutoff", "oracle_cutoff")
    per_seed = {v: {str(s): [] for s in manifest["shots"]} for v in variants}
    episodes = manifest["episodes"][:args.max_episodes] if args.max_episodes else manifest["episodes"]
    for episode in episodes:
        started = time.time()
        record = _episode(inferencer, manifest, episode, args)
        rows = [manifest["support"][i] for i in episode["support_indices"]]
        support_truth = [np.asarray(r["boxes_cxcywh_norm"], np.float32).reshape(-1, 4)[
            np.asarray(k, dtype=np.int64)] for r, k in zip(rows, record["kept"])]
        by_index = {int(p["h5_index"]): p for p in load_jsonl(
            args.work_dir / "predictions" / f"{episode['id']}.jsonl")}
        query_scored = [_scored(by_index[int(q["h5_index"])]) for q in queries]
        _, _, support_cutoff = best_cutoff(
            [_scored(p) for p in record["support"]], support_truth, args.iou_threshold)
        cross_cutoff = (best_cutoff([_scored(p) for p in record["held_out"]],
                                    support_truth, args.iou_threshold)[2]
                        if record["held_out"] else support_cutoff)
        oracle_cutoff = best_cutoff(query_scored, query_truth, args.iou_threshold)[2]
        ap50 = average_precision([b for b, _ in query_scored],
                                 [s for _, s in query_scored], query_truth, 0.5)
        for variant, cutoff in (("default_cutoff", DEFAULT_CUTOFF),
                                ("support_cutoff", support_cutoff),
                                ("crossfit_cutoff", cross_cutoff),
                                ("oracle_cutoff", oracle_cutoff)):
            predictions = [{"h5_index": int(q["h5_index"]),
                            "boxes_cxcywh_norm": boxes[score >= cutoff].tolist()}
                           for q, (boxes, score) in zip(queries, query_scored)]
            result = evaluate_predictions(predictions, queries, args.iou_threshold)
            result.update(seed=episode["seed"], shot=episode["shot"],
                          shot_unit=episode.get("shot_unit", "images"),
                          n_support_images=len(rows),
                          n_exemplars=episode["n_exemplars"],
                          cutoff=float(cutoff), ap50=ap50)
            per_seed[variant][str(episode["shot"])].append(result)
        print(f"PET-DINO {episode['id']}: AP50 {ap50:.3f}  "
              f"F1@0.3 {per_seed['default_cutoff'][str(episode['shot'])][-1]['f1']:.3f}  "
              f"F1@crossfit {per_seed['crossfit_cutoff'][str(episode['shot'])][-1]['f1']:.3f}  "
              f"[{time.time() - started:.0f}s]", flush=True)

    shots = [s for s in manifest["shots"] if per_seed["default_cutoff"][str(s)]]
    report = {
        "method": "PET-DINO Visual-G",
        "method_status": "official cross-image visual-prompt inference",
        "class_name": manifest.get("class_name", "pineapple"),
        "shot_unit": manifest.get("shot_unit", "images"),
        "checkpoint": str(args.checkpoint.resolve()),
        "official_repository_commit": args.repository_commit,
        "manifest": str(args.manifest.resolve()),
        "variants": {
            "default_cutoff": f"released demo's fixed score cutoff {DEFAULT_CUTOFF}",
            "support_cutoff": "score cutoff maximising IoU F1 on the episode's support images",
            "crossfit_cutoff": ("as support_cutoff, each support image scored with an "
                                "embedding from the other support images (one image: in sample)"),
            "oracle_cutoff": "score cutoff maximising IoU F1 on the queries (upper bound)",
        },
        "postprocessing": "no added NMS; PET-DINO native predictions, top 100",
        "iou_threshold": args.iou_threshold,
        "summary": {v: summarise({v: per_seed[v]}, shots)[v] for v in variants} if shots else {},
        "per_seed": per_seed,
    }
    write_json_atomic(args.out, report)
    print(f"wrote {args.out}")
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
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--repository-commit", default="unknown")
    parser.add_argument("--max-episodes", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    namespace = parse_args()
    for field in ("work_dir", "out", "manifest", "pet_root", "config",
                  "checkpoint", "bert"):
        setattr(namespace, field, getattr(namespace, field).resolve())
    namespace.work_dir.mkdir(parents=True, exist_ok=True)
    run(namespace)
