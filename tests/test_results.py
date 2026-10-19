"""The committed per-seed CSVs still say what the paper says.

This is the cheap end of reproduction: it does not re-run anything, it checks
that the results the figures and tables are built from have not drifted, and
that the paired protocol held (every method saw the same five seeds).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

CSV = Path(__file__).resolve().parents[1] / "reports" / "per_seed_csv" / "all_per_seed.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="per-seed CSV not present")


def rows():
    with CSV.open() as handle:
        return list(csv.DictReader(handle))


def cell(data, variant, modality, shot, metric="f1", dataset="pineapple", split="test"):
    values = [float(r[metric]) for r in data
              if r["dataset"] == dataset and r["query_split"] == split
              and r["variant"] == variant and r["modality"] == modality
              and int(r["shot"]) == shot and r[metric]]
    return np.array(values)


def test_every_method_saw_the_same_five_seeds():
    data = rows()
    for variant in ("dinov2", "radio", "pet_dino", "geco2"):
        seeds = {r["seed"] for r in data
                 if r["dataset"] == "pineapple" and r["query_split"] == "test"
                 and r["variant"] == variant and r["modality"] == "rgb"}
        assert seeds == {"0", "1", "2", "3", "4"}, variant


def test_headline_counting_error():
    """Pineapple test, K=40: the numbers behind the count-MAE figure."""
    data = rows()
    expected = {("dinov2", "rgb"): 1.23, ("dinov2", "rgb+depth"): 1.22,
                ("radio", "rgb"): 1.18, ("radio", "rgb+depth"): 1.10,
                ("pet_dino", "rgb"): 3.16, ("geco2", "rgb"): 3.25}
    for (variant, modality), mean in expected.items():
        got = cell(data, variant, modality, 40, metric="count_mae")
        assert len(got) == 5, (variant, modality)
        assert got.mean() == pytest.approx(mean, abs=0.01), (variant, modality)


def test_depth_helps_am_radio_on_every_seed():
    """The paired claim the count-MAE figure rests on, at K=40."""
    data = rows()
    rgb = cell(data, "radio", "rgb", 40, metric="count_mae")
    both = cell(data, "radio", "rgb+depth", 40, metric="count_mae")
    assert np.all(rgb > both), "AM-RADIO no longer wins on all five seeds"


def test_we_beat_both_baselines_on_iou_f1():
    data = rows()
    for shot in (1, 2, 4, 10, 20, 40):
        ours = max(cell(data, v, "rgb+depth", shot).mean() for v in ("dinov2", "radio"))
        for baseline in ("pet_dino", "geco2"):
            theirs = cell(data, baseline, "rgb", shot).mean()
            assert ours > theirs, (shot, baseline)


def test_every_ablation_saw_the_same_five_seeds():
    """Tables 3-5 and Figure 5 compare conditions seed for seed."""
    data = rows()
    variants = {r["variant"] for r in data if r["dataset"] == "pineapple"}
    for variant in sorted(v for v in variants if ":" in v or v == "resnet50"):
        seeds = {r["seed"] for r in data if r["dataset"] == "pineapple"
                 and r["query_split"] == "test" and r["variant"] == variant}
        assert seeds == {"0", "1", "2", "3", "4"}, variant
