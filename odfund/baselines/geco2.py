"""Run a transparent cross-image GeCo2 adaptation on paired episodes.

GeCo2's public model extracts appearance RoIs from the image being queried.
For a leakage-free comparison, this adapter extracts the identical learned RoI
and shape tokens from the selected support images, then passes those tokens to
the unchanged GeCo2 query-attention and box heads.  It does not fine-tune any
weights and it retains the demo's SAM2 box refinement, relative score filter,
and IoU NMS.  Results must therefore be named "GeCo2 cross-image adapter",
not native GeCo2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.ops import nms, roi_align

REPO_ROOT = Path(__file__).resolve().parents[1]
from odfund.baselines.common import (
    evaluate_predictions, load_jsonl, load_manifest, summarise,
    write_json_atomic, xyxy_to_cxcywh,
)


def _image_tensor(path: str, device: torch.device) -> torch.Tensor:
    image = T.ToTensor()(Image.open(path).convert("RGB")).to(device)
    return T.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])(image)


class CrossImageGeCo2:
    """Minimal adapter around the released GeCo2 modules and weights."""

    def __init__(self, root: Path, checkpoint: Path, device: str):
        self.root = root.resolve()
        sys.path.insert(0, str(self.root))
        os.chdir(self.root)
        from models.counter_infer import build_model
        from utils.arg_parser import get_argparser
        from utils.box_ops import boxes_with_scores
        from utils.data import resize_and_pad

        self.boxes_with_scores = boxes_with_scores
        self.resize_and_pad = resize_and_pad
        self.device = torch.device(device)
        model_args = get_argparser().parse_args([])
        model_args.zero_shot = True
        parallel = torch.nn.DataParallel(build_model(model_args).to(self.device))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        parallel.load_state_dict(state["model"], strict=False)
        parallel.eval()
        self.model = parallel.module

    @torch.no_grad()
    def encode_support(self, row: dict) -> dict:
        image = _image_tensor(row["image"], self.device)
        boxes = torch.as_tensor(row["boxes_xyxy_px"], dtype=torch.float32,
                                device=self.device).reshape(-1, 4)
        image, boxes, _ = self.resize_and_pad(
            image, boxes, size=float(self.model.image_size), zero_shot=True)
        feats = self.model.backbone(image.unsqueeze(0))
        reduction = self.model.image_size / feats["vision_features"].shape[-1]

        def pool(feature: torch.Tensor, multiplier: float) -> torch.Tensor:
            values = roi_align(
                feature, [boxes], output_size=1,
                spatial_scale=multiplier / reduction, aligned=True)
            return values[:, :, 0, 0]

        wh = torch.stack((boxes[:, 2] - boxes[:, 0],
                          boxes[:, 3] - boxes[:, 1]), dim=1)
        return {
            "appearance": pool(feats["vision_features"], 1.0).cpu(),
            "appearance_l1": pool(feats["backbone_fpn"][0], 4.0).cpu(),
            "appearance_l2": pool(feats["backbone_fpn"][1], 2.0).cpu(),
            "wh": wh.cpu(),
        }

    def assemble_prototypes(self, rows: list[dict]) -> tuple:
        keys = ("appearance", "appearance_l1", "appearance_l2", "wh")
        joined = {key: torch.cat([row[key] for row in rows], dim=0)
                  .to(self.device) for key in keys}
        shape = self.model.shape_or_objectness(joined["wh"]).unsqueeze(0)
        base = torch.cat((joined["appearance"].unsqueeze(0), shape), dim=1)
        level1 = torch.cat(
            (joined["appearance_l1"].unsqueeze(0), shape), dim=1)
        level2 = torch.cat(
            (joined["appearance_l2"].unsqueeze(0), shape), dim=1)
        return base, [level1, level2]

    @torch.no_grad()
    def predict(self, query: dict, prototypes: tuple,
                relative_threshold: float, nms_iou: float) -> dict:
        image = _image_tensor(query["image"], self.device)
        empty = torch.zeros((0, 4), dtype=torch.float32, device=self.device)
        image, _, _ = self.resize_and_pad(
            image, empty, size=float(self.model.image_size), zero_shot=True)
        batch = image.unsqueeze(0)
        feats = self.model.backbone(batch)
        src = feats["vision_features"]
        base, high_resolution = prototypes
        adapted, _ = self.model.adapt_features(
            image_embeddings=src,
            image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            prototype_embeddings=base,
            hq_features=feats["backbone_fpn"],
            hq_prototypes=high_resolution,
            hq_pos=feats["vision_pos_enc"])

        bs, channels, height, width = adapted.shape
        flattened = adapted.view(bs, channels, -1).permute(0, 2, 1)
        centerness = self.model.class_embed(flattened).view(
            bs, height, width, 1).permute(0, 3, 1, 2)
        offsets = self.model.bbox_embed(flattened).sigmoid().view(
            bs, height, width, 4).permute(0, 3, 1, 2)
        outputs, _ = self.boxes_with_scores(
            centerness, offsets, sort=False, validate=True)

        # Preserve the released inference model's SAM2-derived boxes/scores.
        _, scores_list, corrected_boxes = self.model.sam_mask(feats, outputs)
        boxes = corrected_boxes[0].to(self.device).reshape(-1, 4)
        scores = scores_list[0].reshape(-1).to(self.device)
        if not len(scores):
            kept_boxes = boxes
            kept_scores = scores
        else:
            selected = scores > scores.max() * relative_threshold
            boxes, scores = boxes[selected], scores[selected]
            keep = nms(boxes, scores, nms_iou)
            kept_boxes, kept_scores = boxes[keep], scores[keep]

        boxes_norm = (kept_boxes / float(self.model.image_size)).clamp(0, 1)
        boxes_cxcywh = xyxy_to_cxcywh(boxes_norm.cpu().numpy())
        return {
            "h5_index": int(query["h5_index"]),
            "boxes_cxcywh_norm": boxes_cxcywh.tolist(),
            "scores": kept_scores.cpu().tolist(),
        }


def run(args: argparse.Namespace) -> dict:
    manifest = load_manifest(args.manifest)
    modality = manifest.get("modality", "rgb")
    if not args.geco_root.exists():
        raise FileNotFoundError(f"missing GeCo2 repository: {args.geco_root}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"missing GeCo2 checkpoint: {args.checkpoint}")
    adapter = CrossImageGeCo2(
        args.geco_root, args.checkpoint.resolve(), args.device)

    episodes = manifest["episodes"]
    if args.max_episodes is not None:
        episodes = episodes[:args.max_episodes]
    required_support = sorted({i for episode in episodes
                               for i in episode["support_indices"]})

    # Every selected image is encoded once and persisted; episode construction
    # then only concatenates frozen support tokens. No query information enters.
    support_cache_dir = args.work_dir / "support_cache"
    support_cache_dir.mkdir(parents=True, exist_ok=True)
    support_cache = {}
    for number, support_index in enumerate(required_support, 1):
        row = manifest["support"][support_index]
        cache_path = support_cache_dir / f"{int(row['h5_index']):05d}.pt"
        if cache_path.exists():
            encoded = torch.load(cache_path, map_location="cpu",
                                 weights_only=True)
        else:
            encoded = adapter.encode_support(row)
            temporary = cache_path.with_suffix(".pt.tmp")
            torch.save(encoded, temporary)
            temporary.replace(cache_path)
        support_cache[support_index] = encoded
        print(f"GeCo2 support cache {number}/{len(required_support)}", flush=True)

    prediction_dir = args.work_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    per_seed = {modality: {str(s): [] for s in manifest["shots"]}}
    for episode in episodes:
        started = time.time()
        prediction_file = prediction_dir / f"{episode['id']}.jsonl"
        predictions = load_jsonl(prediction_file)
        complete_indices = {int(row["h5_index"]) for row in predictions}
        prototypes = adapter.assemble_prototypes(
            [support_cache[i] for i in episode["support_indices"]])
        remaining = [q for q in manifest["queries"]
                     if int(q["h5_index"]) not in complete_indices]
        if args.max_queries is not None:
            remaining = remaining[:args.max_queries]
        with prediction_file.open("a") as handle:
            for query_number, query in enumerate(remaining, 1):
                row = adapter.predict(
                    query, prototypes, args.relative_threshold, args.nms_iou)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                print(f"GeCo2 {episode['id']} query "
                      f"{query_number}/{len(remaining)}", flush=True)

        predictions = load_jsonl(prediction_file)
        if len({int(x["h5_index"]) for x in predictions}) == len(manifest["queries"]):
            result = evaluate_predictions(
                predictions, manifest["queries"], args.iou_threshold)
            result.update(seed=episode["seed"], shot=episode["shot"],
                          n_support_images=episode["shot"],
                          n_exemplars=episode["n_exemplars"],
                          relative_threshold=args.relative_threshold,
                          nms_iou=args.nms_iou)
            per_seed[modality][str(episode["shot"])].append(result)
            print(f"GeCo2 {episode['id']}: IoU F1 {result['f1']:.3f}, "
                  f"point F1 {result['point_f1']:.3f}, "
                  f"MAE {result['count_mae']:.3f} "
                  f"[{time.time() - started:.0f}s]", flush=True)

    seen = {(row["shot"], row["seed"])
            for rows in per_seed[modality].values() for row in rows}
    for episode in manifest["episodes"]:
        if (episode["shot"], episode["seed"]) in seen:
            continue
        predictions = load_jsonl(prediction_dir / f"{episode['id']}.jsonl")
        if len({int(x["h5_index"]) for x in predictions}) != len(manifest["queries"]):
            continue
        result = evaluate_predictions(
            predictions, manifest["queries"], args.iou_threshold)
        result.update(seed=episode["seed"], shot=episode["shot"],
                      n_support_images=episode["shot"],
                      n_exemplars=episode["n_exemplars"],
                      relative_threshold=args.relative_threshold,
                      nms_iou=args.nms_iou)
        per_seed[modality][str(episode["shot"])].append(result)

    for rows in per_seed[modality].values():
        rows.sort(key=lambda row: row["seed"])
    completed_shots = [s for s in manifest["shots"]
                       if per_seed[modality][str(s)]]
    report = {
        "method": "GeCo2 cross-image adapter",
        "method_status": ("adapted support/query interface; released model "
                          "weights and detection heads remain frozen"),
        "input_modality": modality,
        "native_input_support": modality == "rgb",
        "depth_adapter": (None if modality == "rgb" else
                          "per-image normalized depth repeated to three channels"),
        "checkpoint": str(args.checkpoint.resolve()),
        "official_repository_commit": args.repository_commit,
        "manifest": str(args.manifest.resolve()),
        "score_filter": ("score > per-image maximum * "
                         f"{args.relative_threshold}"),
        "postprocessing": f"released SAM2 refinement + IoU NMS {args.nms_iou}",
        "iou_threshold": args.iou_threshold,
        "summary": summarise(per_seed, completed_shots) if completed_shots else {},
        "per_seed": per_seed,
    }
    write_json_atomic(args.out, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--geco-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--relative-threshold", type=float, default=0.33)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--repository-commit", default="unknown")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-queries", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    namespace = parse_args()
    namespace.work_dir.mkdir(parents=True, exist_ok=True)
    run(namespace)
