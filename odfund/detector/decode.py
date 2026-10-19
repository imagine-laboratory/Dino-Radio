"""Support-conditioned decoding of a score field into instance boxes.

Thresholding yields a foreground mask; this module turns that mask into
separated instances via watershed seeding, fragment merging, and the
geometry-quality and salience acceptance tests fitted on the support set."""

from __future__ import annotations

import heapq
import numpy as np
from scipy import ndimage

from odfund.detector.geometry import _prf, box_iou, match_iou, peaks
from odfund.detector.otsu import foreground_threshold


def _mask_geometry(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return centre and width/height of a non-empty token mask, normalised."""
    yy, xx = np.nonzero(mask)
    if not len(yy):
        raise ValueError("cannot measure an empty mask")
    grid_y, grid_x = mask.shape
    x1, x2 = xx.min() / grid_x, (xx.max() + 1) / grid_x
    y1, y2 = yy.min() / grid_y, (yy.max() + 1) / grid_y
    return (np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32),
            np.array([x2 - x1, y2 - y1], np.float32))


def _support_activation_masks(score: np.ndarray, boxes: np.ndarray,
                              n_classes: int = 2
                              ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign Otsu-positive support cells to their nearest annotated object.

    A foreground cell is assigned only when its centre lies in an annotated
    box.  If boxes overlap, normalised centre distance breaks the tie.  This
    turns the box annotations into object identities without requiring pixel
    masks and, crucially, records when one object appears as several fragments.
    """
    score = np.asarray(score, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    grid = score.shape[0]
    mask = score >= foreground_threshold(score, n_classes)
    assigned = np.full(mask.shape, -1, dtype=np.int32)
    yy, xx = np.nonzero(mask)
    if len(yy) and len(boxes):
        xy = np.stack([(xx + 0.5) / grid, (yy + 0.5) / grid], axis=1)
        delta = (xy[:, None, :] - boxes[None, :, :2]) / (
            boxes[None, :, 2:] / 2 + 1e-9)
        distance = np.sum(delta**2, axis=2)
        inside = np.all(np.abs(delta) <= 1.0, axis=2)
        distance[~inside] = np.inf
        nearest = np.argmin(distance, axis=1)
        valid = np.isfinite(distance[np.arange(len(xy)), nearest])
        assigned[yy[valid], xx[valid]] = nearest[valid]

    result = []
    for box_index, box in enumerate(boxes):
        object_mask = assigned == box_index
        if object_mask.any():
            result.append((object_mask, box))
    return result


def _shape_cost(span_wh: np.ndarray, templates: np.ndarray) -> float:
    """Distance to the closest support activation shape in log-size space."""
    span_wh = np.maximum(np.asarray(span_wh, dtype=np.float64), 1e-9)
    templates = np.maximum(np.asarray(templates, dtype=np.float64), 1e-9)
    return float(np.min(np.linalg.norm(
        np.log(span_wh[None, :] / templates), axis=1)))


def _otsu_atomic_regions(score: np.ndarray, mask: np.ndarray,
                         min_dist: int,
                         box_templates: np.ndarray,
                         split_cost_threshold: float) -> list[np.ndarray]:
    """Split connected foreground only when it has support-separated modes."""
    components, n_components = ndimage.label(
        mask, structure=np.ones((3, 3), dtype=np.int8))
    regions: list[np.ndarray] = []
    grid = score.shape[0]
    padded = np.pad(score, 1, constant_values=-np.inf)
    neighbourhood = np.stack([
        padded[dy:dy + grid, dx:dx + grid]
        for dy in range(3) for dx in range(3)
    ])
    local_maximum = score >= neighbourhood.max(axis=0)

    for component_id in range(1, n_components + 1):
        component = components == component_id
        # Collapse a flat regional-maximum plateau to one representative;
        # otherwise a broad constant summit can manufacture several seeds.
        maxima, n_maxima = ndimage.label(
            component & local_maximum,
            structure=np.ones((3, 3), dtype=np.int8))
        candidates = []
        for maximum_id in range(1, n_maxima + 1):
            yy, xx = np.nonzero(maxima == maximum_id)
            values = score[yy, xx]
            peak_value = values.max()
            tied = np.nonzero(values == peak_value)[0]
            if len(tied) > 1:
                centre_y, centre_x = yy.mean(), xx.mean()
                tied = tied[np.argmin(
                    (yy[tied] - centre_y) ** 2 + (xx[tied] - centre_x) ** 2)]
            else:
                tied = tied[0]
            candidates.append((int(yy[tied]), int(xx[tied])))
        candidates.sort(key=lambda cell: float(score[cell]), reverse=True)
        seeds: list[tuple[int, int]] = []
        for y, x in candidates:
            if all((y - sy) ** 2 + (x - sx) ** 2 >= min_dist**2
                   for sy, sx in seeds):
                seeds.append((y, x))
        if len(seeds) <= 1:
            regions.append(component)
            continue
        labels = _balanced_seeded_watershed(score, component, seeds)
        pieces = [labels == label for label in range(1, len(seeds) + 1)
                  if np.any(labels == label)]
        full_cost = _shape_cost(_mask_geometry(component)[1], box_templates)
        better_parts = sum(
            _shape_cost(_mask_geometry(piece)[1], box_templates)
            < full_cost - 1e-9 for piece in pieces)
        # A single crown can contain several local maxima.  Split only when at
        # least two watershed children independently resemble support objects
        # more closely than their unsplit parent does.
        regions.extend(
            pieces if (full_cost > split_cost_threshold and better_parts >= 2)
            else [component])
    return regions


def _balanced_seeded_watershed(score: np.ndarray, mask: np.ndarray,
                               seeds: list[tuple[int, int]]) -> np.ndarray:
    """Score watershed whose flat plateaus are shared by nearest marker.

    The older region experiment intentionally retains ``_seeded_watershed``.
    Here geodesic distance is a secondary cost so the strongest marker cannot
    consume an entire equal-score bridge before another valid marker grows.
    """
    score = np.asarray(score, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    level = np.full(mask.shape, np.inf, dtype=np.float32)
    distance = np.full(mask.shape, np.inf, dtype=np.float32)
    heap: list[tuple[float, float, int, int, int]] = []
    for label, (y, x) in enumerate(seeds, start=1):
        labels[y, x] = label
        level[y, x] = -score[y, x]
        distance[y, x] = 0.0
        heapq.heappush(heap, (float(level[y, x]), 0.0, label, y, x))

    neighbours = [(dy, dx, np.sqrt(2.0) if dy and dx else 1.0)
                  for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    height, width = mask.shape
    while heap:
        path_level, path_distance, label, y, x = heapq.heappop(heap)
        if (label != labels[y, x]
                or path_level > level[y, x] + 1e-12
                or path_distance > distance[y, x] + 1e-12):
            continue
        for dy, dx, step in neighbours:
            yy, xx = y + dy, x + dx
            if (yy < 0 or yy >= height or xx < 0 or xx >= width
                    or not mask[yy, xx]):
                continue
            new_level = max(path_level, float(-score[yy, xx]))
            new_distance = path_distance + step
            improves_level = new_level < level[yy, xx] - 1e-12
            ties_level = abs(new_level - level[yy, xx]) <= 1e-12
            improves_distance = new_distance < distance[yy, xx] - 1e-12
            if improves_level or (ties_level and improves_distance):
                level[yy, xx] = new_level
                distance[yy, xx] = new_distance
                labels[yy, xx] = label
                heapq.heappush(
                    heap, (new_level, new_distance, label, yy, xx))
    return labels


def _acceptance_mask(quality: np.ndarray, salience: np.ndarray,
                     prior: dict) -> np.ndarray:
    """Candidates kept by the prior's acceptance rule (see ACCEPTANCE_MODES)."""
    acceptance = prior.get("acceptance", "full")
    if acceptance == "none":
        return np.ones(len(quality), dtype=bool)
    keep = quality >= float(prior.get("quality_threshold", 0.0))
    if acceptance == "full":
        keep = keep | (salience >= float(prior.get("salience_threshold", np.inf)))
    return keep


def _region_gap(left: np.ndarray, right: np.ndarray) -> float:
    """Euclidean gap between two normalised bounding rectangles."""
    left_center, left_wh = _mask_geometry(left)
    right_center, right_wh = _mask_geometry(right)
    gap = np.maximum(
        np.abs(left_center - right_center) - (left_wh + right_wh) / 2, 0.0)
    return float(np.linalg.norm(gap))


def _merge_fragment_regions(regions: list[np.ndarray],
                            templates: np.ndarray,
                            max_gap: float) -> tuple[list[np.ndarray], int]:
    """Merge fragments when their union is more support-like than either part.

    This deliberately uses ``min(cost(A), cost(B))`` rather than the sum.  A
    tiny false component therefore is not absorbed by an already plausible
    object, while two undersized halves separated by an occluder are joined
    when their union recovers a support-like object extent.
    """
    regions = [np.asarray(region, dtype=bool).copy() for region in regions]
    region_ids = list(range(len(regions)))
    centers, spans, costs = {}, {}, {}
    for region_id, region in zip(region_ids, regions):
        center, span = _mask_geometry(region)
        centers[region_id] = center
        spans[region_id] = span
        costs[region_id] = _shape_cost(span, templates)

    # A pair that does not contain the region merged on an iteration is
    # unchanged. Cache its eligibility and union cost rather than recomputing
    # the same masks and geometries after every unrelated merge.
    pair_cost: dict[tuple[int, int], float | None] = {}

    def cached_union_cost(left: int, right: int) -> float | None:
        left_id, right_id = region_ids[left], region_ids[right]
        key = (min(left_id, right_id), max(left_id, right_id))
        if key not in pair_cost:
            gap = np.maximum(
                np.abs(centers[left_id] - centers[right_id])
                - (spans[left_id] + spans[right_id]) / 2, 0.0)
            if float(np.linalg.norm(gap)) > max_gap:
                pair_cost[key] = None
            else:
                union = regions[left] | regions[right]
                pair_cost[key] = _shape_cost(
                    _mask_geometry(union)[1], templates)
        return pair_cost[key]

    merge_count = 0
    while len(regions) > 1:
        best = None
        for left in range(len(regions)):
            for right in range(left + 1, len(regions)):
                # An occluder can cut one object locally, but cannot justify
                # joining arbitrary distant activations merely because their
                # enormous union resembles a rare support-box aspect ratio.
                union_cost = cached_union_cost(left, right)
                if union_cost is None:
                    continue
                left_id, right_id = region_ids[left], region_ids[right]
                improvement = min(costs[left_id], costs[right_id]) - union_cost
                if improvement > 1e-9 and (best is None or improvement > best[0]):
                    best = (improvement, left, right)
        if best is None:
            break
        _, left, right = best
        union = regions[left] | regions[right]
        left_id, right_id = region_ids[left], region_ids[right]
        regions[left] = union
        regions.pop(right)
        region_ids.pop(right)
        center, span = _mask_geometry(union)
        centers[left_id] = center
        spans[left_id] = span
        costs[left_id] = _shape_cost(span, templates)
        centers.pop(right_id)
        spans.pop(right_id)
        costs.pop(right_id)
        for key in [key for key in pair_cost
                    if left_id in key or right_id in key]:
            pair_cost.pop(key)
        merge_count += 1
    return regions, merge_count


ACCEPTANCE_MODES = ("full", "quality", "none")


def fit_otsu_instance_prior(scores, boxes_list, min_dist: int,
                            quality_threshold_scale: float = 1.0,
                            salience_recall_quantile: float | None = None,
                            n_classes: int = 2, *,
                            split: bool = False, merge: bool = True,
                            box_correction: bool = True,
                            acceptance: str = "full") -> dict:
    """Fit mask geometry and candidate acceptance using support objects only.

    ``split``, ``merge``, ``box_correction`` and ``acceptance`` switch
    individual decoder stages for the decoder ablation; the defaults are the
    published detector.  The marker-controlled watershed split is off by
    default: it did not improve IoU F1 on any dataset and raised count MAE on
    all three, so it is not part of the method (``split=True`` restores it).
    ``acceptance`` is "full" (geometry quality or the salience fallback),
    "quality" (geometry quality only) or "none" (every candidate is kept).
    """
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if acceptance not in ACCEPTANCE_MODES:
        raise ValueError(f"acceptance must be one of {ACCEPTANCE_MODES}")
    if not 0 < quality_threshold_scale <= 1:
        raise ValueError("quality_threshold_scale must be in (0, 1]")
    if (salience_recall_quantile is not None
            and not 0 <= salience_recall_quantile <= 1):
        raise ValueError("salience_recall_quantile must be in [0, 1]")
    templates, scale, offset = [], [], []
    all_box_wh = []
    support_object_salience = []
    n_fragmented = 0
    for score, boxes in zip(scores, boxes_list):
        score = np.asarray(score, dtype=np.float32)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes):
            all_box_wh.extend(boxes[:, 2:])
        threshold = foreground_threshold(score, n_classes)
        score_range = max(float(score.max() - threshold), 1e-9)
        grid = score.shape[0]
        yy, xx = np.mgrid[:grid, :grid]
        px, py = (xx + 0.5) / grid, (yy + 0.5) / grid
        for cx, cy, width, height in boxes:
            inside = ((np.abs(px - cx) <= width / 2)
                      & (np.abs(py - cy) <= height / 2))
            if inside.any():
                prominence = (float(score[inside].max()) - threshold) / score_range
                support_object_salience.append(float(np.clip(prominence, 0.0, 1.0)))
        for object_mask, box in _support_activation_masks(
                score, boxes, n_classes):
            activation_center, activation_wh = _mask_geometry(object_mask)
            templates.append(activation_wh)
            scale.append(box[2:] / np.maximum(activation_wh, 1e-9))
            offset.append((box[:2] - activation_center) /
                          np.maximum(box[2:], 1e-9))
            _, n_parts = ndimage.label(
                object_mask, structure=np.ones((3, 3), dtype=np.int8))
            n_fragmented += int(n_parts > 1)

    if not all_box_wh:
        raise ValueError("cannot fit Otsu instance prior without support boxes")
    if not templates:
        # Extremely defensive fallback: if Otsu misses every annotated support
        # box, the annotated extent itself becomes the activation template.
        templates = [np.asarray(wh, dtype=np.float32) for wh in all_box_wh]
        scale = [np.ones(2, dtype=np.float32) for _ in templates]
        offset = [np.zeros(2, dtype=np.float32) for _ in templates]

    box_templates = np.asarray(all_box_wh, dtype=np.float32)
    if len(box_templates) > 1:
        log_wh = np.log(np.maximum(box_templates, 1e-9))
        pair_distance = np.linalg.norm(
            log_wh[:, None, :] - log_wh[None, :, :], axis=2)
        np.fill_diagonal(pair_distance, np.inf)
        split_cost_threshold = float(np.max(pair_distance.min(axis=1)))
    else:
        split_cost_threshold = 0.0

    prior = {
        "n_classes": int(n_classes),
        "split": bool(split),
        "merge": bool(merge),
        "box_correction": bool(box_correction),
        "acceptance": acceptance,
        "templates": np.asarray(templates, dtype=np.float32),
        "box_templates": box_templates,
        "scale": np.asarray(scale, dtype=np.float32),
        "offset": np.asarray(offset, dtype=np.float32),
        "min_dist": int(min_dist),
        "quality_threshold": 0.0,
        "salience_threshold": np.inf,
        "split_cost_threshold": split_cost_threshold,
        "n_support_objects": int(len(all_box_wh)),
        "n_support_activation_objects": int(len(templates)),
        "n_fragmented_support_objects": int(n_fragmented),
    }

    # Candidate quality is purely geometric.  Its acceptance cut is selected
    # on support IoU F1, exactly as the original detector selects its score cut
    # on support F1; query annotations never enter detector construction.
    decoded = [otsu_instance_boxes(score, prior, apply_quality=False)
               for score in scores]
    qualities = np.concatenate([row[1] for row in decoded
                                if len(row[1])]) if any(len(row[1]) for row in decoded) \
        else np.zeros(0, dtype=np.float32)
    candidates = np.unique(np.concatenate([
        np.array([0.0], dtype=np.float64), qualities.astype(np.float64),
        np.array([np.nextafter(float(qualities.max()), np.inf)])
        if len(qualities) else np.array([1.0])
    ]))
    best = (-1.0, -1.0, 0.0, 0.0)
    for threshold in candidates:
        tp = fp = fn = 0
        for (boxes, quality, *_), ground_truth in zip(decoded, boxes_list):
            selected = boxes[quality >= threshold]
            a, b, c = match_iou(selected, ground_truth, 0.5)
            tp, fp, fn = tp + a, fp + b, fn + c
        recall, precision, f1 = _prf(tp, fp, fn)
        choice = (f1, precision, float(threshold), recall)
        if choice > best:
            best = choice
    prior["quality_threshold_base"] = best[2]
    prior["quality_threshold_scale"] = float(quality_threshold_scale)
    prior["quality_threshold"] = best[2] * quality_threshold_scale
    prior["support_iou_f1_base"] = best[0]
    prior["salience_recall_quantile"] = salience_recall_quantile
    if salience_recall_quantile is not None and support_object_salience:
        prior["salience_threshold"] = float(np.quantile(
            support_object_salience, salience_recall_quantile))

    tp = fp = fn = 0
    for (boxes, quality, _, _, _, detail), ground_truth in zip(
            decoded, boxes_list):
        salience = np.asarray(detail["candidate_salience"], dtype=np.float32)
        keep = _acceptance_mask(quality, salience, prior)
        selected = boxes[keep]
        a, b, c = match_iou(selected, ground_truth, 0.5)
        tp, fp, fn = tp + a, fp + b, fn + c
    recall, precision, f1 = _prf(tp, fp, fn)
    prior["support_iou_f1"] = f1
    prior["support_precision"] = precision
    prior["support_recall"] = recall
    return prior


def select_otsu_classes(scores, boxes_list, min_dist: int,
                        candidates=(2, 3), **prior_kwargs) -> tuple[int, dict, dict]:
    """Choose the Otsu class count on the support set, never on query labels.

    The prior already reports how well the fitted detector reproduces the very
    boxes it was built from (`support_iou_f1`).  That number is the natural
    model-order criterion: a class count that mistakes foliage for fruit cannot
    fit its own support.  Ties keep the smallest count, so a field that is
    genuinely two-population keeps the published two-class behaviour.
    """
    fitted = {n: fit_otsu_instance_prior(scores, boxes_list, min_dist,
                                         n_classes=n, **prior_kwargs)
              for n in candidates}
    chosen = max(fitted, key=lambda n: (fitted[n]["support_iou_f1"], -n))
    return chosen, fitted[chosen], {
        int(n): float(prior["support_iou_f1"]) for n, prior in fitted.items()}


def otsu_instance_boxes(score: np.ndarray, prior: dict, *,
                        apply_quality: bool = True
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                   np.ndarray, np.ndarray, dict]:
    """Decode one score field into support-conditioned variable boxes.

    Otsu defines semantic foreground.  Marker-controlled watershed splits
    connected regions only at modes separated by the support object scale.
    Disconnected pieces are then merged when their union is geometrically more
    consistent with a support activation than either piece alone.
    """
    score = np.asarray(score, dtype=np.float32)
    if score.ndim != 2 or score.shape[0] != score.shape[1]:
        raise ValueError(f"score map must be square 2-D, got {score.shape}")
    threshold = foreground_threshold(score, int(prior.get("n_classes", 2)))
    mask = score >= threshold
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    empty_values = np.zeros((0,), dtype=np.float32)
    empty_centers = np.zeros((0, 2), dtype=np.float32)
    empty_labels = np.zeros(mask.shape, dtype=np.int32)
    if not mask.any():
        return (empty_boxes, empty_values, empty_centers, mask, empty_labels,
                {"otsu_threshold": float(threshold), "atomic_regions": 0,
                 "merged_fragments": 0, "candidate_instances": 0,
                 "accepted_instances": 0, "candidate_salience": [],
                 "accepted_by_geometry": 0,
                 "accepted_by_salience_fallback": 0})

    templates = np.asarray(prior["templates"], dtype=np.float32)
    box_templates = np.asarray(
        prior.get("box_templates", templates), dtype=np.float32)
    if prior.get("split", False):
        atomic = _otsu_atomic_regions(
            score, mask, int(prior["min_dist"]), box_templates,
            float(prior.get("split_cost_threshold", 0.0)))
    else:
        components, n_components = ndimage.label(
            mask, structure=np.ones((3, 3), dtype=np.int8))
        atomic = [components == label
                  for label in range(1, n_components + 1)]
    if prior.get("merge", True):
        regions, n_merges = _merge_fragment_regions(
            atomic, box_templates, int(prior["min_dist"]) / score.shape[0])
    else:
        regions, n_merges = atomic, 0
    if prior.get("box_correction", True):
        scale = np.median(np.asarray(prior["scale"], dtype=np.float32), axis=0)
        offset = np.median(np.asarray(prior["offset"], dtype=np.float32), axis=0)
    else:
        scale = np.ones(2, dtype=np.float32)
        offset = np.zeros(2, dtype=np.float32)
    boxes, quality, salience, centers = [], [], [], []
    kept_regions = []
    for region in regions:
        activation_center, activation_wh = _mask_geometry(region)
        predicted_wh = activation_wh * scale
        predicted_wh = np.clip(predicted_wh, 1 / score.shape[0], 1.0)
        predicted_center = activation_center + offset * predicted_wh
        predicted_center = np.minimum(
            np.maximum(predicted_center, predicted_wh / 2), 1 - predicted_wh / 2)
        distances = np.linalg.norm(
            np.log(np.maximum(predicted_wh[None, :], 1e-9) /
                   np.maximum(box_templates, 1e-9)), axis=1)
        boxes.append(np.r_[predicted_center, predicted_wh])
        centers.append(predicted_center)
        quality.append(float(np.exp(-distances.min())))
        score_range = max(float(score.max() - threshold), 1e-9)
        prominence = (float(score[region].max()) - threshold) / score_range
        salience.append(float(np.clip(prominence, 0.0, 1.0)))
        kept_regions.append(region)

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    quality = np.asarray(quality, dtype=np.float32)
    salience = np.asarray(salience, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 2)
    geometry_keep = quality >= float(prior.get("quality_threshold", 0.0))
    salience_keep = salience >= float(prior.get("salience_threshold", np.inf))
    if apply_quality:
        keep = _acceptance_mask(quality, salience, prior)
    else:
        keep = np.ones(len(quality), dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    accepted_regions = [region for region, accepted in zip(kept_regions, keep)
                        if accepted]
    for label, region in enumerate(accepted_regions, start=1):
        labels[region] = label
    diagnostics = {
        "otsu_threshold": float(threshold),
        "atomic_regions": int(len(atomic)),
        "merged_fragments": int(n_merges),
        "candidate_instances": int(len(regions)),
        "accepted_instances": int(keep.sum()),
        "quality_threshold": float(prior.get("quality_threshold", 0.0)),
        "salience_threshold": float(prior.get("salience_threshold", np.inf)),
        "candidate_salience": salience.tolist(),
        "accepted_by_geometry": int((keep & geometry_keep).sum()),
        "accepted_by_salience_fallback": int(
            (keep & ~geometry_keep & salience_keep).sum()),
    }
    return boxes[keep], quality[keep], centers[keep], mask, labels, diagnostics


def _seeded_watershed(score: np.ndarray, mask: np.ndarray,
                      seeds: list[tuple[int, int]]) -> np.ndarray:
    """Split an 8-connected mask by flooding downhill from score-map peaks.

    Each pixel joins the seed reachable through the highest-similarity path.
    This is the marker-controlled watershed operation needed here, implemented
    directly on the tiny token grid to avoid an additional image-library
    dependency.
    """
    score = np.asarray(score, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    cost = np.full(mask.shape, np.inf, dtype=np.float32)
    heap: list[tuple[float, int, int, int]] = []
    for label, (y, x) in enumerate(seeds, start=1):
        labels[y, x] = label
        cost[y, x] = -score[y, x]
        heapq.heappush(heap, (float(cost[y, x]), label, y, x))

    neighbours = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if dy or dx]
    h, w = mask.shape
    while heap:
        path_cost, label, y, x = heapq.heappop(heap)
        if label != labels[y, x] or path_cost > cost[y, x] + 1e-12:
            continue
        for dy, dx in neighbours:
            yy, xx = y + dy, x + dx
            if yy < 0 or yy >= h or xx < 0 or xx >= w or not mask[yy, xx]:
                continue
            new_cost = max(path_cost, float(-score[yy, xx]))
            if new_cost < cost[yy, xx] - 1e-12:
                cost[yy, xx] = new_cost
                labels[yy, xx] = label
                heapq.heappush(heap, (new_cost, label, yy, xx))
    return labels


def region_boxes(score: np.ndarray, threshold: float, min_dist: int,
                 nms_iou: float = 0.5, max_n: int = 64
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return variable boxes, confidence, and their watershed-seed centres."""
    score = np.asarray(score, dtype=np.float32)
    if score.ndim != 2 or score.shape[0] != score.shape[1]:
        raise ValueError(f"score map must be square 2-D, got {score.shape}")
    grid = score.shape[0]
    mask = score >= threshold
    if not mask.any():
        return (np.zeros((0, 4), np.float32),
                np.zeros((0,), np.float32), np.zeros((0, 2), np.float32))

    # Candidate summits seed instances inside the foreground mask.
    peak_xy = peaks(score, min_dist, threshold, max_n=max_n)
    seeds = []
    for x, y in peak_xy:
        yy, xx = min(int(y * grid), grid - 1), min(int(x * grid), grid - 1)
        if mask[yy, xx] and (yy, xx) not in seeds:
            seeds.append((yy, xx))

    # Global distance suppression can leave a disconnected component without a
    # peak. Give every 8-connected component at least its own strongest seed.
    components, n_components = ndimage.label(mask, structure=np.ones((3, 3), int))
    for component in range(1, n_components + 1):
        present = any(components[y, x] == component for y, x in seeds)
        if present:
            continue
        yy, xx = np.nonzero(components == component)
        best = int(np.argmax(score[yy, xx]))
        seeds.append((int(yy[best]), int(xx[best])))

    labels = _seeded_watershed(score, mask, seeds)
    boxes, confidence, centers = [], [], []
    for label in range(1, len(seeds) + 1):
        yy, xx = np.nonzero(labels == label)
        if not len(yy):
            continue
        x1, x2 = xx.min() / grid, (xx.max() + 1) / grid
        y1, y2 = yy.min() / grid, (yy.max() + 1) / grid
        boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        confidence.append(float(score[yy, xx].max()))
        seed_y, seed_x = seeds[label - 1]
        centers.append(((seed_x + 0.5) / grid, (seed_y + 0.5) / grid))

    if not boxes:
        return (np.zeros((0, 4), np.float32),
                np.zeros((0,), np.float32), np.zeros((0, 2), np.float32))
    boxes = np.asarray(boxes, dtype=np.float32)
    confidence = np.asarray(confidence, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32)

    # Bounding rectangles of disjoint watershed regions can overlap. Standard
    # IoU NMS retains the higher-scoring proposal rather than averaging boxes.
    order = np.argsort(-confidence)
    keep = []
    while len(order) and len(keep) < max_n:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        overlap = box_iou(boxes[i:i + 1], boxes[rest])[0]
        order = rest[overlap <= nms_iou]
    keep = np.asarray(keep, dtype=np.int64)
    return boxes[keep], confidence[keep], centers[keep]


def prior_record(prior: dict) -> dict:
    """JSON-safe episode metadata, without storing every support template.

    The fitted prior carries one row per support object; the per-episode record
    keeps only the medians and the fitted thresholds, which is what the ablation
    tables read back.
    """
    templates = np.asarray(prior["templates"])
    scale = np.asarray(prior["scale"])
    offset = np.asarray(prior["offset"])
    return {
        "n_classes": int(prior.get("n_classes", 2)),
        "n_support_objects": int(prior["n_support_objects"]),
        "n_support_activation_objects": int(prior["n_support_activation_objects"]),
        "n_fragmented_support_objects": int(prior["n_fragmented_support_objects"]),
        "activation_wh_median": np.median(templates, axis=0).tolist(),
        "mask_to_box_scale_median": np.median(scale, axis=0).tolist(),
        "mask_to_box_offset_median": np.median(offset, axis=0).tolist(),
        "quality_threshold": float(prior["quality_threshold"]),
        "quality_threshold_base": float(prior["quality_threshold_base"]),
        "quality_threshold_scale": float(prior["quality_threshold_scale"]),
        "salience_recall_quantile": prior["salience_recall_quantile"],
        "salience_threshold": float(prior["salience_threshold"]),
        "split_cost_threshold": float(prior["split_cost_threshold"]),
        "support_iou_f1": float(prior["support_iou_f1"]),
        "support_precision": float(prior["support_precision"]),
        "support_recall": float(prior["support_recall"]),
    }
