"""Episode evaluation and support-fitted threshold selection."""

from __future__ import annotations

import numpy as np

from odfund.detector.decode import otsu_instance_boxes, region_boxes
from odfund.detector.geometry import _prf, centers_to_boxes, match, match_iou, peaks


def evaluate_regions(scores, boxes_list, min_dist, threshold, nms_iou=0.5,
                     iou_threshold=0.5):
    """Evaluate variable watershed boxes with both box and centre matching."""
    point_tp = point_fp = point_fn = 0
    box_tp = box_fp = box_fn = 0
    cerr = []
    for score, gt in zip(scores, boxes_list):
        pred, _, centers = region_boxes(score, threshold, min_dist, nms_iou)
        a, c, d = match(centers, gt)
        point_tp, point_fp, point_fn = point_tp + a, point_fp + c, point_fn + d
        a, c, d = match_iou(pred, gt, iou_threshold)
        box_tp, box_fp, box_fn = box_tp + a, box_fp + c, box_fn + d
        cerr.append(abs(len(pred) - len(gt)))
    point_rec, point_prec, point_f1 = _prf(point_tp, point_fp, point_fn)
    box_rec, box_prec, box_f1 = _prf(box_tp, box_fp, box_fn)
    return {
        "recall": box_rec,
        "precision": box_prec,
        "f1": box_f1,
        "point_recall": point_rec,
        "point_precision": point_prec,
        "point_f1": point_f1,
        "count_mae": float(np.mean(cerr)) if cerr else 0.0,
        "iou_threshold": float(iou_threshold),
    }


def evaluate_otsu_instances(scores, boxes_list, prior, iou_threshold=0.5):
    """Evaluate the support-conditioned Otsu split-and-merge decoder."""
    point_tp = point_fp = point_fn = 0
    box_tp = box_fp = box_fn = 0
    count_error = []
    diagnostics = []
    for score, ground_truth in zip(scores, boxes_list):
        boxes, _, centers, _, _, detail = otsu_instance_boxes(score, prior)
        a, b, c = match(centers, ground_truth)
        point_tp, point_fp, point_fn = (
            point_tp + a, point_fp + b, point_fn + c)
        a, b, c = match_iou(boxes, ground_truth, iou_threshold)
        box_tp, box_fp, box_fn = box_tp + a, box_fp + b, box_fn + c
        count_error.append(abs(len(boxes) - len(ground_truth)))
        diagnostics.append(detail)
    point_rec, point_prec, point_f1 = _prf(point_tp, point_fp, point_fn)
    box_rec, box_prec, box_f1 = _prf(box_tp, box_fp, box_fn)
    return {
        "recall": box_rec,
        "precision": box_prec,
        "f1": box_f1,
        "point_recall": point_rec,
        "point_precision": point_prec,
        "point_f1": point_f1,
        "count_mae": float(np.mean(count_error)) if count_error else 0.0,
        "iou_threshold": float(iou_threshold),
        "mean_atomic_regions": float(np.mean([
            row["atomic_regions"] for row in diagnostics])) if diagnostics else 0.0,
        "mean_merged_fragments": float(np.mean([
            row["merged_fragments"] for row in diagnostics])) if diagnostics else 0.0,
        "mean_accepted_instances": float(np.mean([
            row["accepted_instances"] for row in diagnostics])) if diagnostics else 0.0,
    }


def pick_region_threshold(scores, boxes_list, min_dist, nms_iou=0.5,
                          iou_threshold=0.5, q_min=0.50, q_max=0.99,
                          q_step=0.01):
    """Fit the region-mask threshold using support-set box IoU F1 only."""
    flat = np.concatenate([np.asarray(s).ravel() for s in scores])
    best = (-1.0, float(np.quantile(flat, 0.9)))
    for q in np.arange(q_min, q_max + q_step / 2, q_step):
        threshold = float(np.quantile(flat, min(q, 1.0)))
        f1 = evaluate_regions(scores, boxes_list, min_dist, threshold,
                              nms_iou, iou_threshold)["f1"]
        if f1 > best[0]:
            best = (f1, threshold)
    return best[1]


def evaluate(scores, boxes_list, min_dist, threshold, box_wh=None, iou_threshold=0.5):
    point_tp = point_fp = point_fn = 0
    box_tp = box_fp = box_fn = 0
    cerr = []
    for s, b in zip(scores, boxes_list):
        p = peaks(s, min_dist, threshold)
        a, c, d = match(p, b)
        point_tp, point_fp, point_fn = point_tp + a, point_fp + c, point_fn + d
        if box_wh is not None:
            a, c, d = match_iou(centers_to_boxes(p, box_wh), b, iou_threshold)
            box_tp, box_fp, box_fn = box_tp + a, box_fp + c, box_fn + d
        cerr.append(abs(len(p) - len(b)))
    point_rec, point_prec, point_f1 = _prf(point_tp, point_fp, point_fn)
    result = {
        "point_recall": point_rec,
        "point_precision": point_prec,
        "point_f1": point_f1,
        "count_mae": float(np.mean(cerr)) if cerr else 0.0,
    }
    if box_wh is None:  # Backward-compatible point metrics for auxiliary callers.
        result.update(recall=point_rec, precision=point_prec, f1=point_f1)
    else:
        box_rec, box_prec, box_f1 = _prf(box_tp, box_fp, box_fn)
        result.update(recall=box_rec, precision=box_prec, f1=box_f1,
                      iou_threshold=float(iou_threshold))
    return result


def pick_threshold(scores, boxes_list, min_dist, box_wh=None, iou_threshold=0.5):
    """Choose the score cut on the SUPPORT images only -- never on the queries."""
    flat = np.concatenate([s.ravel() for s in scores])
    best = (-1.0, float(np.quantile(flat, 0.9)))
    for q in np.arange(0.70, 0.995, 0.01):
        t = float(np.quantile(flat, q))
        f1 = evaluate(scores, boxes_list, min_dist, t, box_wh, iou_threshold)["f1"]
        if f1 > best[0]:
            best = (f1, t)
    return best[1]


def support_min_dist(boxes_list, grid: int) -> int:
    """Typical support-box side in grid cells, used as peak separation.

    Only annotated support boxes may determine this value. Query/evaluation
    boxes must never be used to configure the detector.
    """
    wh = [np.asarray(boxes)[:, 2:] for boxes in boxes_list if len(boxes)]
    if not wh:
        raise ValueError("cannot estimate min_dist: the support set has no boxes")
    return max(1, int(round(float(np.median(np.concatenate(wh))) * grid)))
