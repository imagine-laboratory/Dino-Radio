"""Shared episode preparation and evaluation for external few-shot detectors.

The benchmark deliberately exports RGB crops and a JSON manifest.  PET-DINO
and GeCo2 need incompatible Python environments, so this small interchange
format keeps episode selection and metric computation identical without making
either external repository a dependency of OD-Fund-D.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from odfund import paths
from PIL import Image

METRICS = (
    "f1", "recall", "precision", "point_f1", "point_recall",
    "point_precision", "count_mae",
)


_PATH_KEYS = re.compile(r"\$\{([a-z0-9_]+)\}")


def _expand(value, path: Path):
    """Substitute ``${key}`` with the corresponding :mod:`odfund.paths` entry.

    Baseline configs name an interpreter, a checkout and a checkpoint, all of
    which live somewhere different on every machine.  Writing them as
    ``${geco2_python}`` keeps the config portable: the machine-specific half
    moves to ``paths.local.yaml`` (or the environment) and is written once,
    rather than once per config.
    """
    if isinstance(value, dict):
        return {k: _expand(v, path) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, path) for v in value]
    if not isinstance(value, str):
        return value
    for key in _PATH_KEYS.findall(value):
        resolved = paths.get(key)
        if not resolved:
            raise SystemExit(
                f"{path} refers to ${{{key}}}, which is not configured.\n"
                f"  add it to {paths.REPO_ROOT / 'paths.local.yaml'} "
                f"(copy paths.example.yaml to start), or export the matching "
                f"environment variable")
        value = value.replace("${" + key + "}", resolved)
    return value


def load_yaml(path: Path) -> dict:
    """Load a YAML mapping, expanding any ``${path_key}`` placeholders."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read the benchmark config") from exc
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML value must be a mapping")
    return _expand(data, Path(path))


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    out = boxes.copy()
    out[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2
    out[:, 2:] = boxes[:, :2] + boxes[:, 2:] / 2
    return out


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    out = boxes.copy()
    out[:, :2] = (boxes[:, :2] + boxes[:, 2:]) / 2
    out[:, 2:] = boxes[:, 2:] - boxes[:, :2]
    return out


def _record(dataset, local_index: int, image_path: Path, block: int | None) -> dict:
    sample = dataset[local_index]
    boxes = sample["boxes"].numpy().astype(np.float32)
    return {
        "h5_index": int(sample["index"]),
        "local_index": int(local_index),
        "block": None if block is None else int(block),
        "image": str(image_path.resolve()),
        "width": int(dataset.size),
        "height": int(dataset.size),
        "boxes_cxcywh_norm": boxes.tolist(),
        "boxes_xyxy_px": (cxcywh_to_xyxy(boxes) * dataset.size).tolist(),
    }


def prepare_manifest(h5_path: Path, export_dir: Path, manifest_path: Path,
                     shots: list[int], seeds: int, query_split: str = "val",
                     image_size: int = 544, modality: str = "rgb",
                     class_name: str = "pineapple",
                     shot_unit: str = "images") -> dict:
    """Create paired support draws and export the requested three-channel input.

    ``shot_unit`` decides what K counts (see ``odfund.episodes.draw_episode``);
    each episode lists, per support image, which of its boxes are annotated.
    """
    import h5py

    from odfund.data.h5 import PineappleH5, crop_boxes
    from odfund.episodes import draw_episode

    h5_path = Path(h5_path).resolve()
    export_dir = Path(export_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)
    if not shots or min(shots) < 1:
        raise ValueError("shots must contain positive integers")
    if seeds < 1:
        raise ValueError("seeds must be positive")
    if modality not in ("rgb", "depth"):
        raise ValueError("external baselines support only rgb or depth inputs")

    train = PineappleH5(h5_path, "train", size=image_size, augment=False,
                        render_box_targets=False)
    query = PineappleH5(h5_path, query_split, size=image_size, augment=False,
                        render_box_targets=False)
    train_rows = [i for i in range(len(train))
                  if train._has_labels[train.indices[i]] and
                  train._box_count[train.indices[i]] > 0]
    query_rows = [i for i in range(len(query))
                  if query._has_labels[query.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
        all_boxes = h5["boxes"][:]
    train_blocks = np.asarray([block[train.indices[i]] for i in train_rows])
    unique_blocks = np.unique(train_blocks)
    if shot_unit == "images" and max(shots) > len(unique_blocks):
        raise ValueError(
            f"requested {max(shots)} shots but train has only "
            f"{len(unique_blocks)} annotated capture blocks")
    # Boxes that survive the deterministic centre crop, in dataset order --
    # what the detector's feature cache holds for the same images.
    side, x0 = train.src_h, (train.src_w - train.src_h) // 2
    box_counts = []
    for local in train_rows:
        row = int(train.indices[local])
        start = int(train._box_start[row])
        boxes = all_boxes[start:start + int(train._box_count[row])]
        box_counts.append(len(crop_boxes(np.asarray(boxes), x0, 0, side,
                                         train.src_w, train.src_h)))

    episodes = []
    required_train_positions: set[int] = set()
    for shot in shots:
        for seed in range(seeds):
            try:
                picks = draw_episode(train_blocks, box_counts, shot, seed, shot_unit)
            except ValueError as exc:  # this seed cannot reach K objects
                print(f"skipping K={shot} seed {seed}: {exc}", flush=True)
                continue
            positions = [position for position, _ in picks]
            required_train_positions.update(positions)
            episodes.append({
                "id": (f"k{shot:02d}_seed{seed:02d}" if shot_unit == "images"
                       else f"n{shot:03d}_seed{seed:02d}"),
                "shot": int(shot),
                "shot_unit": shot_unit,
                "seed": int(seed),
                "support_positions": positions,
                "support_boxes_kept": [kept.tolist() for _, kept in picks],
                "support_h5_indices": [int(train.indices[train_rows[p]])
                                       for p in positions],
            })

    image_dir = export_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    def export(dataset, local_index: int, prefix: str) -> Path:
        h5_index = int(dataset.indices[local_index])
        path = image_dir / f"{prefix}_{h5_index:05d}.png"
        if not path.exists():
            values = dataset[local_index][modality].numpy()
            values = np.clip(np.rint((values.transpose(1, 2, 0) + 1) * 127.5),
                             0, 255).astype(np.uint8)
            if values.shape[2] == 1:
                values = np.repeat(values, 3, axis=2)
            Image.fromarray(values, mode="RGB").save(path)
        return path

    support = []
    position_to_manifest_index = {}
    for position in sorted(required_train_positions):
        local_index = train_rows[position]
        path = export(train, local_index, "support")
        position_to_manifest_index[position] = len(support)
        support.append(_record(train, local_index, path,
                               int(train_blocks[position])))

    queries = []
    for local_index in query_rows:
        path = export(query, local_index, f"query_{query_split}")
        queries.append(_record(query, local_index, path, None))

    for episode in episodes:
        episode["support_indices"] = [
            position_to_manifest_index[p] for p in episode.pop("support_positions")]
        episode["n_exemplars"] = int(sum(
            len(kept) for kept in episode["support_boxes_kept"]))

    manifest = {
        "format_version": 1,
        "protocol": f"paired cross-image {modality} few-shot detection",
        "h5": str(h5_path),
        "modality": modality,
        "class_name": class_name,
        "query_split": query_split,
        "image_size": int(image_size),
        "shots": [int(s) for s in shots],
        "shot_unit": shot_unit,
        "seeds": int(seeds),
        "selection": ("one annotated image from each independently sampled "
                      "capture block; RNG is reset for every (shot, seed)"),
        "support": support,
        "queries": queries,
        "episodes": episodes,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2))
    temporary.replace(manifest_path)
    return manifest


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text())
    if manifest.get("format_version") != 1:
        raise ValueError(f"unsupported manifest format in {path}")
    return manifest


def _bipartite_count(valid: np.ndarray, quality: np.ndarray | None = None) -> int:
    from scipy.optimize import linear_sum_assignment

    valid = np.asarray(valid, dtype=bool)
    if not valid.size or 0 in valid.shape:
        return 0
    if quality is None:
        quality = np.zeros(valid.shape, dtype=np.float64)
    reward = valid * (min(valid.shape) + 1.0 + np.clip(quality, 0, 1))
    rows, cols = linear_sum_assignment(-reward)
    return int(valid[rows, cols].sum())


def _box_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    pred = cxcywh_to_xyxy(pred).clip(0, 1)
    gt = cxcywh_to_xyxy(gt).clip(0, 1)
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), dtype=np.float32)
    lo = np.maximum(pred[:, None, :2], gt[None, :, :2])
    hi = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    wh = np.clip(hi - lo, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    pa = np.prod(np.clip(pred[:, 2:] - pred[:, :2], 0, None), axis=1)
    ga = np.prod(np.clip(gt[:, 2:] - gt[:, :2], 0, None), axis=1)
    return inter / (pa[:, None] + ga[None, :] - inter + 1e-9)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * recall * precision / max(recall + precision, 1e-9)
    return recall, precision, f1


def evaluate_predictions(predictions: list[dict], queries: list[dict],
                         iou_threshold: float = 0.5) -> dict:
    """Evaluate already-filtered normalized cxcywh boxes with shared metrics."""
    by_index = {int(row["h5_index"]): row for row in predictions}
    iou_tp = iou_fp = iou_fn = 0
    point_tp = point_fp = point_fn = 0
    count_error = []
    for query in queries:
        h5_index = int(query["h5_index"])
        if h5_index not in by_index:
            raise ValueError(f"missing prediction for query HDF5 row {h5_index}")
        pred = np.asarray(by_index[h5_index]["boxes_cxcywh_norm"],
                          dtype=np.float32).reshape(-1, 4)
        gt = np.asarray(query["boxes_cxcywh_norm"],
                        dtype=np.float32).reshape(-1, 4)
        iou = _box_iou(pred, gt)
        matched = _bipartite_count(iou >= iou_threshold, iou)
        iou_tp += matched
        iou_fp += len(pred) - matched
        iou_fn += len(gt) - matched

        if len(pred) and len(gt):
            centre = pred[:, :2]
            inside = ((np.abs(centre[:, None, 0] - gt[None, :, 0])
                       <= gt[None, :, 2] / 2)
                      & (np.abs(centre[:, None, 1] - gt[None, :, 1])
                         <= gt[None, :, 3] / 2))
            matched_point = _bipartite_count(inside, iou)
        else:
            matched_point = 0
        point_tp += matched_point
        point_fp += len(pred) - matched_point
        point_fn += len(gt) - matched_point
        count_error.append(abs(len(pred) - len(gt)))

    recall, precision, f1 = _prf(iou_tp, iou_fp, iou_fn)
    point_recall, point_precision, point_f1 = _prf(
        point_tp, point_fp, point_fn)
    return {
        "recall": recall, "precision": precision, "f1": f1,
        "point_recall": point_recall,
        "point_precision": point_precision,
        "point_f1": point_f1,
        "count_mae": float(np.mean(count_error)) if count_error else 0.0,
        "iou_threshold": float(iou_threshold),
        "n_predictions": int(sum(
            len(row["boxes_cxcywh_norm"]) for row in predictions)),
    }


def best_cutoff(scored, truth_list, iou_threshold):
    """Score cutoff maximising IoU F1, found in one greedy pass.

    Detections are visited in descending score order and each takes the best
    unmatched ground truth it overlaps (the matching AP uses), so the true
    positives at every cutoff come from one cumulative sum.  Only the choice
    of cutoff uses this; the reported F1 at that cutoff is recomputed with the
    one-to-one bipartite matching every method is scored with.
    """
    from odfund.detector.geometry import box_iou

    records, n_truth = [], 0
    for (boxes, score), truth in zip(scored, truth_list):
        n_truth += len(truth)
        order = np.argsort(-score, kind="mergesort")
        iou = (box_iou(boxes[order], truth) if len(boxes) and len(truth)
               else np.zeros((len(boxes), len(truth))))
        taken = np.zeros(len(truth), dtype=bool)
        for i, index in enumerate(order):
            hit = False
            if len(truth):
                candidates = np.where(~taken, iou[i], -1.0)
                j = int(np.argmax(candidates))
                if candidates[j] >= iou_threshold:
                    taken[j] = hit = True
            records.append((float(score[index]), hit))
    if not records:
        return 0.0, 0.0, 0.0
    records.sort(key=lambda r: -r[0])
    values = np.asarray([r[0] for r in records])
    hits = np.cumsum([r[1] for r in records])
    count = np.arange(1, len(records) + 1)
    # A cutoff can only sit at the last copy of a tied score.
    last = np.r_[values[1:] != values[:-1], True]
    precision = hits / count
    recall = hits / max(n_truth, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    f1 = np.where(last, f1, -1.0)
    best = int(np.argmax(f1))
    return float(f1[best]), float(precision[best]), float(values[best])


def summarise(per_seed: dict, shots: list[int]) -> dict:
    """Mean, sample SD, and t-based 95% CI for the paper-facing metrics."""
    from scipy import stats

    output = {modality: {} for modality in per_seed}
    for modality, by_shot in per_seed.items():
        for shot in shots:
            rows = by_shot[str(shot)]
            cell = {"n_seeds": len(rows)}
            for metric in METRICS:
                values = np.asarray([row[metric] for row in rows], dtype=float)
                mean = float(values.mean())
                sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                half = (float(stats.t.ppf(0.975, len(values) - 1))
                        * sd / np.sqrt(len(values)) if len(values) > 1 else 0.0)
                cell[metric] = mean
                cell[f"{metric}_sd"] = sd
                cell[f"{metric}_ci95"] = half
            output[modality][str(shot)] = cell
    return output


def load_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    rows = []
    lines = Path(path).read_text().splitlines()
    for line_number, line in enumerate(lines, 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if line_number != len(lines):
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSON") from exc
                # A killed process can leave only its final append incomplete.
                # Recover the previous complete query checkpoints atomically.
                recovered = "".join(json.dumps(row) + "\n" for row in rows)
                temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
                temporary.write_text(recovered)
                temporary.replace(path)
                print(f"recovered truncated final record in {path}")
    return rows


def write_json_atomic(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)
