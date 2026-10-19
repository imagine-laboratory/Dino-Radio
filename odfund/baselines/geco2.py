"""Run a cross-image GeCo2 adaptation on the shared paired seeds.

GeCo2's public model extracts its exemplar RoIs from the image being queried.
For a leakage-free comparison this adapter takes the exemplars from the seed's
annotated support boxes instead -- the same K boxes every method receives --
extracts GeCo2's learned appearance (three feature levels) and shape tokens
from the support images, and passes them to the unchanged GeCo2
query-adaptation and box heads.  No weight is fine-tuned.  Results must be
named "GeCo2 (cross-image exemplars)", not native GeCo2.

Everything else follows the GeCo2 release:

* scale (``--scale-rule exemplar80``, GeCo2's test-time practice): an image is
  resized so that the mean exemplar side is at most 80 px, then zero-padded to
  1024.  A support image uses its own annotated boxes; a query has no
  exemplars, so it uses the mean size of the seed's support exemplars.
  ``fixed1024`` reproduces the earlier adapter, which resized every image to
  1024 regardless of exemplar size;
* SAM2 box refinement, detections centred in the padding removed, and NMS 0.5
  on the objectness score ``box_v``, as in ``inference.py`` / ``demo_gradio.py``.

Operating points reported per seed: the demo default (``box_v`` above 0.33 x
the image maximum), the benchmark default (0.11 x), the absolute ``box_v``
cutoff that maximises F1 on the seed's support images (cross-fitted when there
are two or more support images), and AP50 computed as the benchmark does
(0.11 x filter, ranked by SAM2 IoU).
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

from odfund.baselines.common import (
    best_cutoff, evaluate_predictions, load_jsonl, load_manifest, summarise,
    write_json_atomic, xyxy_to_cxcywh,
)
from odfund.detector.geometry import average_precision

DEMO_RELATIVE = 0.33
BENCHMARK_RELATIVE = 0.11
TOP_K = 300


def _image_tensor(path: str, device: torch.device) -> torch.Tensor:
    image = T.ToTensor()(Image.open(path).convert("RGB")).to(device)
    return T.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])(image)


class CrossImageGeCo2:
    """Minimal adapter around the released GeCo2 modules and weights."""

    def __init__(self, root: Path, checkpoint: Path, device: str, scale_rule: str):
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
        self.scale_rule = scale_rule
        model_args = get_argparser().parse_args([])
        model_args.zero_shot = True  # as demo_gradio.py builds the inference model
        parallel = torch.nn.DataParallel(build_model(model_args).to(self.device))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        parallel.load_state_dict(state["model"], strict=False)
        parallel.eval()
        self.model = parallel.module
        self.cache: dict = {}

    def _prepare(self, image: torch.Tensor, exemplars_px: torch.Tensor):
        """Resize + pad as GeCo2 does; returns (canvas image, exemplars, scale)."""
        zero_shot = self.scale_rule == "fixed1024" or not len(exemplars_px)
        return self.resize_and_pad(image, exemplars_px, size=float(self.model.image_size),
                                   zero_shot=zero_shot)

    @torch.no_grad()
    def encode_support(self, row: dict, keep: list[int]) -> dict:
        key = (int(row["h5_index"]), tuple(keep))
        if key in self.cache:
            return self.cache[key]
        image = _image_tensor(row["image"], self.device)
        boxes = torch.as_tensor(row["boxes_xyxy_px"], dtype=torch.float32,
                                device=self.device).reshape(-1, 4)[keep]
        image, boxes, _ = self._prepare(image, boxes)
        feats = self.model.backbone(image.unsqueeze(0))
        reduction = self.model.image_size / feats["vision_features"].shape[-1]

        def pool(feature: torch.Tensor, multiplier: float) -> torch.Tensor:
            return roi_align(feature, [boxes], output_size=1,
                             spatial_scale=multiplier / reduction, aligned=True)[:, :, 0, 0]

        wh = torch.stack((boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]), dim=1)
        encoded = {"appearance": pool(feats["vision_features"], 1.0).cpu(),
                   "appearance_l1": pool(feats["backbone_fpn"][0], 4.0).cpu(),
                   "appearance_l2": pool(feats["backbone_fpn"][1], 2.0).cpu(),
                   "wh": wh.cpu()}
        self.cache[key] = encoded
        return encoded

    def prototypes(self, encoded: list[dict]) -> tuple:
        joined = {k: torch.cat([e[k] for e in encoded]).to(self.device)
                  for k in ("appearance", "appearance_l1", "appearance_l2", "wh")}
        shape = self.model.shape_or_objectness(joined["wh"]).unsqueeze(0)
        return (torch.cat((joined["appearance"].unsqueeze(0), shape), dim=1),
                [torch.cat((joined["appearance_l1"].unsqueeze(0), shape), dim=1),
                 torch.cat((joined["appearance_l2"].unsqueeze(0), shape), dim=1)])

    @torch.no_grad()
    def predict(self, row: dict, prototypes: tuple, mean_exemplar_px) -> dict:
        """All NMS-surviving detections of one image, with box_v and SAM2 IoU."""
        image = _image_tensor(row["image"], self.device)
        side = float(max(image.shape[-2:]))
        w, h = mean_exemplar_px
        pseudo = torch.tensor([[0.0, 0.0, w, h]], device=self.device)
        image, _, scale = self._prepare(image, pseudo)
        feats = self.model.backbone(image.unsqueeze(0))
        base, high_resolution = prototypes
        adapted, _ = self.model.adapt_features(
            image_embeddings=feats["vision_features"],
            image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            prototype_embeddings=base, hq_features=feats["backbone_fpn"],
            hq_prototypes=high_resolution, hq_pos=feats["vision_pos_enc"])
        bs, channels, height, width = adapted.shape
        flat = adapted.view(bs, channels, -1).permute(0, 2, 1)
        centerness = self.model.class_embed(flat).view(bs, height, width, 1).permute(0, 3, 1, 2)
        offsets = self.model.bbox_embed(flat).sigmoid().view(bs, height, width, 4).permute(0, 3, 1, 2)
        outputs, _ = self.boxes_with_scores(centerness, offsets, sort=False, validate=True)
        _, ious, corrected = self.model.sam_mask(feats, outputs)
        boxes = corrected[0].to(self.device).reshape(-1, 4)
        box_v = outputs[0]["box_v"].reshape(-1).to(self.device)
        iou = ious[0].reshape(-1).to(self.device)
        extent = side * scale  # canvas pixels covered by the real image
        centre = (boxes[:, :2] + boxes[:, 2:]) / 2
        inside = (centre[:, 0] < extent) & (centre[:, 1] < extent)
        boxes, box_v, iou = boxes[inside], box_v[inside], iou[inside]
        if len(boxes):
            keep = nms(boxes, box_v, 0.5)
            keep = keep[torch.argsort(box_v[keep], descending=True)][:TOP_K]
            boxes, box_v, iou = boxes[keep], box_v[keep], iou[keep]
        normalised = (boxes / extent).clamp(0, 1).cpu().numpy()
        return {"h5_index": int(row["h5_index"]),
                "boxes_cxcywh_norm": xyxy_to_cxcywh(normalised).tolist(),
                "box_v": box_v.cpu().tolist(), "iou": iou.cpu().tolist()}


def _mean_exemplar(rows, kept) -> tuple[float, float]:
    boxes = np.concatenate([np.asarray(r["boxes_xyxy_px"], np.float32).reshape(-1, 4)[k]
                            for r, k in zip(rows, kept)])
    return float((boxes[:, 2] - boxes[:, 0]).mean()), float((boxes[:, 3] - boxes[:, 1]).mean())


def _scored(prediction, key="box_v"):
    return (np.asarray(prediction["boxes_cxcywh_norm"], np.float32).reshape(-1, 4),
            np.asarray(prediction[key], np.float32))


def _relative(prediction, fraction):
    boxes, score = _scored(prediction)
    return boxes[score > fraction * score.max()] if len(score) else boxes


def _episode(adapter, manifest, episode, args) -> dict:
    """Every prediction one seed needs, cached so a rerun resumes."""
    done = args.work_dir / "episodes" / f"{episode['id']}.json"
    if done.exists():
        return json.loads(done.read_text())
    rows = [manifest["support"][i] for i in episode["support_indices"]]
    kept = episode.get("support_boxes_kept") or [
        list(range(len(r["boxes_cxcywh_norm"]))) for r in rows]
    encoded = [adapter.encode_support(r, list(k)) for r, k in zip(rows, kept)]
    prototypes = adapter.prototypes(encoded)
    mean = _mean_exemplar(rows, kept)
    query_file = args.work_dir / "predictions" / f"{episode['id']}.jsonl"
    query_file.parent.mkdir(parents=True, exist_ok=True)
    done_queries = {int(r["h5_index"]) for r in load_jsonl(query_file)}
    with query_file.open("a") as handle:
        for query in manifest["queries"]:
            if int(query["h5_index"]) in done_queries:
                continue
            handle.write(json.dumps(adapter.predict(query, prototypes, mean)) + "\n")
            handle.flush()
    support = [adapter.predict(r, prototypes, mean) for r in rows]
    held_out = []
    if len(rows) >= 2:
        for i, row in enumerate(rows):
            others = [j for j in range(len(rows)) if j != i]
            held_out.append(adapter.predict(
                row, adapter.prototypes([encoded[j] for j in others]),
                _mean_exemplar([rows[j] for j in others], [kept[j] for j in others])))
    record = {"support": support, "held_out": held_out,
              "kept": [list(map(int, k)) for k in kept]}
    done.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(done, record)
    return record


def run(args) -> dict:
    manifest = load_manifest(args.manifest)
    for path, label in ((args.geco_root, "GeCo2 repository"), (args.checkpoint, "GeCo2 checkpoint")):
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")
    adapter = CrossImageGeCo2(args.geco_root, args.checkpoint.resolve(), args.device,
                              args.scale_rule)
    queries = manifest["queries"]
    truth = [np.asarray(q["boxes_cxcywh_norm"], np.float32).reshape(-1, 4) for q in queries]
    variants = ("demo_relative", "benchmark_relative", "support_cutoff", "crossfit_cutoff")
    per_seed = {v: {str(s): [] for s in manifest["shots"]} for v in variants}
    for episode in manifest["episodes"][:args.max_episodes] if args.max_episodes else manifest["episodes"]:
        started = time.time()
        record = _episode(adapter, manifest, episode, args)
        rows = [manifest["support"][i] for i in episode["support_indices"]]
        support_truth = [np.asarray(r["boxes_cxcywh_norm"], np.float32).reshape(-1, 4)[
            np.asarray(k, np.int64)] for r, k in zip(rows, record["kept"])]
        by_index = {int(p["h5_index"]): p for p in load_jsonl(
            args.work_dir / "predictions" / f"{episode['id']}.jsonl")}
        predictions = [by_index[int(q["h5_index"])] for q in queries]
        support_cut = best_cutoff([_scored(p) for p in record["support"]], support_truth, 0.5)[2]
        cross_cut = (best_cutoff([_scored(p) for p in record["held_out"]], support_truth, 0.5)[2]
                     if record["held_out"] else support_cut)
        ap_boxes, ap_scores = [], []
        for p in predictions:  # benchmark AP: 0.11 x filter, ranked by SAM2 IoU
            boxes, box_v = _scored(p)
            _, iou = _scored(p, "iou")
            keep = box_v > BENCHMARK_RELATIVE * box_v.max() if len(box_v) else box_v > 0
            ap_boxes.append(boxes[keep]); ap_scores.append(iou[keep])
        ap50 = average_precision(ap_boxes, ap_scores, truth, 0.5)
        selections = {
            "demo_relative": [_relative(p, DEMO_RELATIVE) for p in predictions],
            "benchmark_relative": [_relative(p, BENCHMARK_RELATIVE) for p in predictions],
            "support_cutoff": [_scored(p)[0][_scored(p)[1] >= support_cut] for p in predictions],
            "crossfit_cutoff": [_scored(p)[0][_scored(p)[1] >= cross_cut] for p in predictions],
        }
        for variant, kept_boxes in selections.items():
            result = evaluate_predictions(
                [{"h5_index": int(q["h5_index"]), "boxes_cxcywh_norm": b.tolist()}
                 for q, b in zip(queries, kept_boxes)], queries, 0.5)
            result.update(seed=episode["seed"], shot=episode["shot"],
                          shot_unit=episode.get("shot_unit", "images"),
                          n_support_images=len(rows), n_exemplars=episode["n_exemplars"],
                          ap50=ap50)
            per_seed[variant][str(episode["shot"])].append(result)
        print(f"GeCo2 {episode['id']}: AP50 {ap50:.3f}  F1@0.33rel "
              f"{per_seed['demo_relative'][str(episode['shot'])][-1]['f1']:.3f}  F1@crossfit "
              f"{per_seed['crossfit_cutoff'][str(episode['shot'])][-1]['f1']:.3f}  "
              f"[{time.time() - started:.0f}s]", flush=True)
    shots = [s for s in manifest["shots"] if per_seed["demo_relative"][str(s)]]
    report = {
        "method": "GeCo2 (cross-image exemplars)",
        "scale_rule": args.scale_rule,
        "modality": manifest.get("modality", "rgb"),
        "shot_unit": manifest.get("shot_unit", "images"),
        "checkpoint": str(args.checkpoint.resolve()),
        "official_repository_commit": args.repository_commit,
        "manifest": str(args.manifest.resolve()),
        "variants": {
            "demo_relative": f"box_v > {DEMO_RELATIVE} x image maximum (demo default)",
            "benchmark_relative": f"box_v > {BENCHMARK_RELATIVE} x image maximum (inference.py)",
            "support_cutoff": "absolute box_v cutoff maximising IoU F1 on the support images",
            "crossfit_cutoff": "as support_cutoff, each support image scored with exemplars "
                               "from the other support images (one image: in sample)",
        },
        "summary": {v: summarise({v: per_seed[v]}, shots)[v] for v in variants} if shots else {},
        "per_seed": per_seed,
    }
    write_json_atomic(args.out, report)
    print(f"wrote {args.out}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--geco-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scale-rule", choices=("exemplar80", "fixed1024"), default="exemplar80")
    parser.add_argument("--repository-commit", default="unknown")
    parser.add_argument("--max-episodes", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    namespace = parse_args()
    for field in ("work_dir", "out", "manifest", "geco_root", "checkpoint"):
        setattr(namespace, field, getattr(namespace, field).resolve())
    namespace.work_dir.mkdir(parents=True, exist_ok=True)
    run(namespace)
