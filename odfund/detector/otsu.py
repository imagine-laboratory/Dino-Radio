"""Otsu thresholding: the classic two-class rule and an exact multi-level
extension by dynamic programming over the distinct observed scores."""

from __future__ import annotations

import numpy as np


def otsu_threshold(values: np.ndarray) -> float:
    """Exact Otsu split over the observed scores (no histogram-bin choice)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("Otsu threshold requires at least one finite score")
    unique, counts = np.unique(values, return_counts=True)
    if len(unique) == 1:
        return float(unique[0])

    cumulative_count = np.cumsum(counts, dtype=np.float64)
    cumulative_sum = np.cumsum(unique * counts, dtype=np.float64)
    total_count, total_sum = cumulative_count[-1], cumulative_sum[-1]
    left_count = cumulative_count[:-1]
    right_count = total_count - left_count
    left_mean = cumulative_sum[:-1] / left_count
    right_mean = (total_sum - cumulative_sum[:-1]) / right_count
    between_class_variance = (
        left_count * right_count * (left_mean - right_mean) ** 2)
    split = int(np.argmax(between_class_variance))
    return float((unique[split] + unique[split + 1]) / 2)


def multilevel_otsu_thresholds(values: np.ndarray, n_classes: int) -> list[float]:
    """Exact `n_classes`-way Otsu split over the observed scores.

    Otsu's two-class criterion assumes the field holds two populations of
    comparable mass.  A canopy that shows soil/sky, foliage, and fruit holds
    three, and the two-class cut then falls *below* the foliage mode and
    reports it as foreground.  Maximising the same between-class variance over
    `n_classes-1` cuts recovers the fruit population as the top class.

    Maximising between-class variance is equivalent to maximising the sum of
    w_k * mu_k^2 over classes, because the total mean is fixed.  That form is
    additive over contiguous groups of sorted values, so an exact dynamic
    program replaces the exhaustive search.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("Otsu threshold requires at least one finite score")
    unique, counts = np.unique(values, return_counts=True)
    if len(unique) <= n_classes - 1:
        # Fewer distinct scores than requested cuts: split between every pair.
        return [float((unique[i] + unique[i + 1]) / 2)
                for i in range(len(unique) - 1)]
    if len(unique) > 4096:
        # The dynamic program is quadratic in the number of distinct values.
        # Token fields carry at most a few thousand; quantise anything larger
        # so this stays bounded rather than allocating a huge cost matrix.
        edges = np.quantile(unique, np.linspace(0, 1, 4097))
        index = np.clip(np.searchsorted(edges, unique, side="right") - 1, 0, 4095)
        merged_counts = np.bincount(index, weights=counts, minlength=4096)
        merged_sums = np.bincount(index, weights=unique * counts, minlength=4096)
        keep = merged_counts > 0
        counts = merged_counts[keep]
        unique = merged_sums[keep] / counts

    n_values = len(unique)
    weight = np.concatenate([[0.0], np.cumsum(counts, dtype=np.float64)])
    total = np.concatenate([[0.0], np.cumsum(unique * counts, dtype=np.float64)])
    # cost[a, b] is the class score of values[a:b]; -inf where b <= a.
    span_weight = weight[None, :] - weight[:, None]
    span_total = total[None, :] - total[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where(span_weight > 0, span_total**2 / span_weight, -np.inf)

    best = cost[0].copy()
    choice = np.zeros((n_classes, n_values + 1), dtype=np.int64)
    for level in range(1, n_classes):
        candidate = best[:, None] + cost
        choice[level] = np.argmax(candidate, axis=0)
        best = candidate[choice[level], np.arange(n_values + 1)]

    boundaries, cut = [], n_values
    for level in range(n_classes - 1, 0, -1):
        cut = int(choice[level][cut])
        boundaries.append(cut)
    return [float((unique[cut - 1] + unique[cut]) / 2)
            for cut in sorted(boundaries)]


def foreground_threshold(values: np.ndarray, n_classes: int = 2) -> float:
    """The cut separating the top Otsu class from everything below it."""
    if n_classes == 2:
        return otsu_threshold(values)
    return multilevel_otsu_thresholds(values, n_classes)[-1]
