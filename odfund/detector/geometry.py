"""Peaks, boxes, matching, and the precision/recall arithmetic on top.

Everything here is pure geometry over score maps and box arrays -- no
decoding and no encoder state -- which is what lets both :mod:`decode` and
:mod:`metrics` depend on it without a cycle."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def peaks(score, min_dist, threshold, max_n=64):
    g = score.shape[0]
    pad = np.pad(score, 1, constant_values=-1e9)
    neigh = np.stack([pad[dy:dy + g, dx:dx + g] for dy in range(3) for dx in range(3)])
    cand = (score >= neigh.max(0)) & (score >= threshold)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return np.zeros((0, 2), np.float32)
    kept = []
    for i in np.argsort(-score[ys, xs]):
        y, x = int(ys[i]), int(xs[i])
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_dist**2 for ky, kx in kept):
            kept.append((y, x))
        if len(kept) >= max_n:
            break
    return np.array([[(x + 0.5) / g, (y + 0.5) / g] for y, x in kept], np.float32)


def peaks_with_suppressed(score, min_dist, threshold, max_n=64):
    """Like `peaks`, but also returns the candidates NMS discarded for being
    too close to an already-kept, higher-scoring peak.

    Those suppressed candidates are exactly where a genuine second nearby
    object would end up if one were sitting there -- the `min_dist` radius
    is what causes two adjacent objects to collapse into one detection at a
    coarse grid, and this is the entry point for a second, finer-grained
    pass that checks whether a suppressed candidate is real (see
    `fewshot_detection_refine.py`).
    """
    g = score.shape[0]
    pad = np.pad(score, 1, constant_values=-1e9)
    neigh = np.stack([pad[dy:dy + g, dx:dx + g] for dy in range(3) for dx in range(3)])
    cand = (score >= neigh.max(0)) & (score >= threshold)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    kept, suppressed = [], []
    for i in np.argsort(-score[ys, xs]):
        y, x = int(ys[i]), int(xs[i])
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_dist**2 for ky, kx in kept):
            kept.append((y, x))
        else:
            suppressed.append((y, x))
        if len(kept) >= max_n:
            break

    def to_xy(pts):
        return np.array([[(x + 0.5) / g, (y + 0.5) / g] for y, x in pts], np.float32)

    return to_xy(kept), to_xy(suppressed)


def bipartite_match(valid: np.ndarray, quality: np.ndarray | None = None) -> int:
    """Maximum-cardinality one-to-one matching, quality-breaking among ties."""
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2:
        raise ValueError(f"valid match matrix must be 2-D, got {valid.shape}")
    n_pred, n_gt = valid.shape
    if n_pred == 0 or n_gt == 0:
        return 0
    if quality is None:
        quality = np.zeros(valid.shape, dtype=np.float64)
    else:
        quality = np.asarray(quality, dtype=np.float64)
        if quality.shape != valid.shape:
            raise ValueError(f"quality shape {quality.shape} != valid shape {valid.shape}")

    # Each valid edge earns a base reward larger than every possible aggregate
    # quality difference, so cardinality is optimised first and quality second.
    base = min(n_pred, n_gt) + 1.0
    reward = valid * (base + np.clip(quality, 0.0, 1.0))
    rows, cols = linear_sum_assignment(-reward)
    return int(valid[rows, cols].sum())


def match(pred, boxes):
    """One-to-one point matching: a prediction is valid inside a ground-truth box."""
    pred = np.asarray(pred)
    boxes = np.asarray(boxes)
    if len(boxes) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(boxes)
    inside = (
        (np.abs(pred[:, None, 0] - boxes[None, :, 0]) <= boxes[None, :, 2] / 2)
        & (np.abs(pred[:, None, 1] - boxes[None, :, 1]) <= boxes[None, :, 3] / 2)
    )
    tp = bipartite_match(inside)
    return tp, len(pred) - tp, len(boxes) - tp


def centers_to_boxes(centers: np.ndarray, box_wh: np.ndarray) -> np.ndarray:
    """Point predictions -> normalised cxcywh boxes with support-fitted size."""
    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 2)
    box_wh = np.asarray(box_wh, dtype=np.float32).reshape(2)
    return np.concatenate([centers, np.broadcast_to(box_wh, (len(centers), 2))], axis=1)


def box_iou(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Pairwise IoU for normalised cxcywh boxes, clipped to the image boundary."""
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)

    def xyxy(boxes):
        lo = boxes[:, :2] - boxes[:, 2:] / 2
        hi = boxes[:, :2] + boxes[:, 2:] / 2
        return np.concatenate([lo, hi], axis=1).clip(0.0, 1.0)

    p, g = xyxy(pred_boxes), xyxy(gt_boxes)
    inter_lo = np.maximum(p[:, None, :2], g[None, :, :2])
    inter_hi = np.minimum(p[:, None, 2:], g[None, :, 2:])
    inter_wh = np.clip(inter_hi - inter_lo, 0.0, None)
    inter = inter_wh[..., 0] * inter_wh[..., 1]
    p_area = np.prod(np.clip(p[:, 2:] - p[:, :2], 0.0, None), axis=1)
    g_area = np.prod(np.clip(g[:, 2:] - g[:, :2], 0.0, None), axis=1)
    return inter / (p_area[:, None] + g_area[None, :] - inter + 1e-9)


def match_iou(pred_boxes, gt_boxes, iou_threshold=0.5):
    """One-to-one box matching at a fixed IoU threshold."""
    pred_boxes = np.asarray(pred_boxes).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes).reshape(-1, 4)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    iou = box_iou(pred_boxes, gt_boxes)
    tp = bipartite_match(iou >= iou_threshold, quality=iou)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * recall * precision / max(recall + precision, 1e-9)
    return recall, precision, f1


def average_precision(boxes_list, confidence_list, truth_list,
                      iou_threshold: float = 0.5, max_dets: int = 100) -> float:
    """Single-class COCO-style AP at one IoU threshold (101-point, maxDets)."""
    records, n_truth = [], 0
    for boxes, confidence, truth in zip(boxes_list, confidence_list, truth_list):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
        truth = np.asarray(truth, dtype=np.float32).reshape(-1, 4)
        n_truth += len(truth)
        order = np.argsort(-confidence, kind="mergesort")[:max_dets]
        boxes, confidence = boxes[order], confidence[order]
        iou = (box_iou(boxes, truth) if len(boxes) and len(truth)
               else np.zeros((len(boxes), len(truth))))
        taken = np.zeros(len(truth), dtype=bool)
        for i in range(len(boxes)):
            best, best_j = min(iou_threshold, 1 - 1e-10), -1
            for j in range(len(truth)):
                if not taken[j] and iou[i, j] >= best:
                    best, best_j = iou[i, j], j
            if best_j >= 0:
                taken[best_j] = True
            records.append((confidence[i], best_j >= 0))
    if n_truth == 0:
        return float("nan")
    if not records:
        return 0.0
    records.sort(key=lambda r: -r[0])
    hit = np.asarray([r[1] for r in records], dtype=np.float64)
    tp, fp = np.cumsum(hit), np.cumsum(1 - hit)
    recall = tp / n_truth
    precision = tp / np.maximum(tp + fp, 1e-12)
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0
                          for i in index]))
