"""Regression tests for the detector's numerics.

These pin the values the paper's results were produced with.  They need no
dataset, no GPU and no network, so they are the fastest way to tell whether a
refactor changed behaviour: if a number here moves, the results move too.

The inputs are deliberately non-degenerate -- several of these functions take
*normalised cxcywh* boxes and silently return zeros for pixel coordinates,
which would make a golden value that tests nothing.  The assertions at the top
of :func:`_fixtures` guard against that.

    pytest tests/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# Only the descriptor test needs torch. Skipping keeps the rest of the suite --
# thresholding, prototypes, geometry, decoding -- runnable in a minimal
# environment instead of aborting collection.
torch = pytest.importorskip("torch", reason="torch not installed")

from odfund.detector import (
    area_to_core,
    box_iou,
    foreground_threshold,
    match_iou,
    multilevel_otsu_thresholds,
    otsu_threshold,
    patch_labels,
    peaks,
    prototype,
    region_boxes,
    support_min_dist,
    whitened_prototype,
)
from odfund.encoders.backbones import descriptors

GOLDEN = json.loads((Path(__file__).parent / "golden_values.json").read_text())


def _fixtures():
    """The exact inputs golden_values.json was generated from."""
    rng = np.random.default_rng(1234)
    values = rng.normal(size=800) * 3.0
    dim, rows = 48, 300
    flat = rng.normal(size=(rows, dim)).astype(np.float32)
    labels = rng.integers(-1, 2, size=rows)
    n = 6
    gt = np.stack([rng.uniform(.2, .8, n), rng.uniform(.2, .8, n),
                   rng.uniform(.06, .16, n), rng.uniform(.06, .16, n)], 1)
    pred = gt + rng.normal(scale=.015, size=gt.shape)
    score = rng.normal(size=(32, 32))
    rgb = torch.from_numpy(rng.normal(size=(1024, 16)).astype(np.float32))
    depth = torch.from_numpy(rng.normal(size=(1024, 16)).astype(np.float32))
    # A silent format mistake here would make every golden value vacuous.
    assert box_iou(pred, gt).max() > 0.5
    return values, flat, labels, gt, pred, score, rgb, depth


def head(array, k=5):
    return [round(float(x), 12) for x in np.asarray(array).ravel()[:k]]


def test_otsu_thresholds():
    values = _fixtures()[0]
    assert otsu_threshold(values) == pytest.approx(GOLDEN["otsu_threshold"])
    assert foreground_threshold(values, 2) == pytest.approx(GOLDEN["foreground_threshold_c2"])
    assert foreground_threshold(values, 3) == pytest.approx(GOLDEN["foreground_threshold_c3"])
    for classes in (3, 4):
        assert multilevel_otsu_thresholds(values, classes) == \
            pytest.approx(GOLDEN[f"multilevel_otsu_{classes}"])


def test_two_class_multilevel_agrees_with_classic_otsu():
    """C=2 must dispatch to the classic rule, not merely approximate it."""
    rng = np.random.default_rng(99)
    for _ in range(25):
        values = rng.normal(size=int(rng.integers(60, 3000))) * rng.uniform(.1, 8)
        assert foreground_threshold(values, 2) == otsu_threshold(values)


def test_prototypes():
    _, flat, labels, *_ = _fixtures()
    assert head(prototype(flat, labels)) == pytest.approx(GOLDEN["prototype_head"])
    for key, shrinkage in (("whitened_auto_head", "auto"),
                           ("whitened_lw_head", "ledoit-wolf"),
                           ("whitened_015_head", 0.15)):
        assert head(whitened_prototype(flat, labels, shrinkage=shrinkage)) == \
            pytest.approx(GOLDEN[key])


def test_whitened_prototype_is_unit_norm():
    _, flat, labels, *_ = _fixtures()
    for shrinkage in ("auto", "ledoit-wolf", 0.15):
        direction = np.asarray(whitened_prototype(flat, labels, shrinkage=shrinkage))
        assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-5)


def test_patch_labels_and_area_ladder():
    gt = _fixtures()[3]
    counts = [int((np.asarray(patch_labels(gt, 32)) == k).sum()) for k in (-1, 0, 1)]
    assert counts == GOLDEN["patch_labels_counts"]
    assert sum(counts) == 32 * 32
    assert [area_to_core(a) for a in (25., 50., 100.)] == \
        pytest.approx(GOLDEN["area_to_core"])


def test_geometry_and_matching():
    _, _, _, gt, pred, score, _, _ = _fixtures()
    assert float(box_iou(pred, gt).sum()) == pytest.approx(GOLDEN["box_iou_sum"])
    assert float(box_iou(pred, gt).max()) == pytest.approx(GOLDEN["box_iou_max"])
    assert [int(x) for x in match_iou(pred, gt, 0.5)] == GOLDEN["match_iou"]
    assert support_min_dist([gt], 32) == GOLDEN["support_min_dist"]
    assert len(np.asarray(peaks(score, 2, 0.0))) == GOLDEN["n_peaks_md2"]


def test_match_iou_is_one_to_one():
    """Total assignments can never exceed the smaller of the two box sets."""
    _, _, _, gt, pred, *_ = _fixtures()
    tp, fp, fn = match_iou(pred, gt, 0.5)
    assert tp + fp == len(pred)
    assert tp + fn == len(gt)


def test_region_decoding():
    score = _fixtures()[5]
    boxes = region_boxes(score, 0.5, 2, 0.5)[0]
    assert len(np.asarray(boxes)) == GOLDEN["region_boxes_n"]
    assert head(boxes, 8) == pytest.approx(GOLDEN["region_boxes_head"])


def test_descriptors():
    *_, rgb, depth = _fixtures()
    for mode in ("rgb", "depth", "rgb+depth"):
        key = f"descriptors_{mode.replace('+', '_')}_sum"
        assert float(descriptors(rgb, depth, mode).sum()) == pytest.approx(GOLDEN[key])


def test_watershed_split_is_off_by_default():
    """The published decoder has no watershed split; --split is ablation only."""
    import inspect
    from odfund.detector.decode import fit_otsu_instance_prior
    assert inspect.signature(fit_otsu_instance_prior).parameters["split"].default is False
