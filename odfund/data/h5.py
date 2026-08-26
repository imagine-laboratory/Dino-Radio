"""Dataset over the packed pineapple HDF5.

Serves aligned (RGB, depth, box) triples as square crops at the RAE input size.

Two things drive the design:

* There are only 4908 frames, so augmentation has to work hard. The stored
  960x544 frame yields many distinct 544x544 crops (416 px of horizontal
  freedom), and nadir aerial imagery has no canonical up, so the full dihedral
  group of 8 (flips x 90-degree rotations) is label-preserving. Between them
  that is a large multiplier on an otherwise tiny dataset.

* Boxes are rendered into dense maps (CenterNet-style centre heatmap + size
  map) rather than served as a set. That turns "generate the labels" into
  "decode two more channels", so the box branch needs no change to the latent,
  the flow model, or the sampler -- and box sets come back out by taking local
  maxima of the decoded heatmap.

`has_labels` is carried through and must gate the box losses: the 2913 frames
without annotations were never passed through annotation, and are *not*
verified-empty images.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
# CenterNet-style target rendering
# --------------------------------------------------------------------------- #


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    """CornerNet radius: the largest blur that still keeps IoU >= min_overlap."""
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 - np.sqrt(max(b1**2 - 4 * a1 * c1, 0))) / (2 * a1)
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 - np.sqrt(max(b2**2 - 4 * a2 * c2, 0))) / (2 * a2)
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + np.sqrt(max(b3**2 - 4 * a3 * c3, 0))) / (2 * a3)
    return max(1.0, min(r1, r2, r3))


def render_targets(
    boxes: np.ndarray,
    size: int,
    sigma_mode: str = "proportional",
    sigma_scale: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes (K, 4) in normalised cxcywh -> (heat, size_map, size_mask).

    heat      (1, S, S) float32 in [0, 1], Gaussian peaks at box centres
    size_map  (2, S, S) float32, log(w) and log(h) of the owning box
    size_mask (1, S, S) float32, where size_map carries a real value

    `sigma_mode` controls how wide each centre blob is, and it matters more here
    than it does for an ordinary detector:

    "cornernet"     the standard IoU-derived radius. For this data that is a
                    ~8 px blob in a 256 px image -- smaller than one 16 px
                    token cell of the RAE latent, so it is unlikely to survive
                    the bottleneck either on reconstruction or on sampling.
    "proportional"  elliptical, sigma = (w, h) * sigma_scale in pixels. Blobs
                    scale with their object and stay low-frequency, which is
                    what an image decoder and a latent flow model can actually
                    represent. Localisation does not suffer: taking the argmax
                    of a broad smooth blob is matched filtering, and is *more*
                    robust to decoder noise than a sharp spike, not less.

    The size map is likewise filled over the blob's support rather than at the
    single centre pixel, for the same reason.
    """
    heat = np.zeros((1, size, size), np.float32)
    size_map = np.zeros((2, size, size), np.float32)
    size_mask = np.zeros((1, size, size), np.float32)
    if len(boxes) == 0:
        return heat, size_map, size_mask

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for cx, cy, w, h in boxes:
        # pixel i covers [i/size, (i+1)/size), so its centre is (i+0.5)/size.
        # Rendering at cx*size instead would put every blob half a pixel off,
        # which both biases decode_boxes and breaks flip/rotation equivariance.
        px, py = cx * size - 0.5, cy * size - 0.5
        bw, bh = max(w * size, 1.0), max(h * size, 1.0)

        if sigma_mode == "cornernet":
            r = gaussian_radius(bh, bw)
            sx = sy = max(r / 3.0, 0.7)
        elif sigma_mode == "proportional":
            sx, sy = max(bw * sigma_scale, 1.0), max(bh * sigma_scale, 1.0)
        else:
            raise ValueError(f"unknown sigma_mode {sigma_mode!r}")

        g = np.exp(-(((xx - px) ** 2) / (2 * sx**2) + ((yy - py) ** 2) / (2 * sy**2)))
        g[g < 1e-4] = 0.0
        # overlapping objects: keep the strongest claim on each pixel
        np.maximum(heat[0], g, out=heat[0])

        support = g >= 0.3
        if not support.any():  # degenerate tiny box: at least mark the centre
            support[int(round(py)) % size, int(round(px)) % size] = True
        # a later, closer object overwrites the size of an earlier one
        size_map[0][support] = np.log(w + 1e-6)
        size_map[1][support] = np.log(h + 1e-6)
        size_mask[0][support] = 1.0

    return heat, size_map, size_mask


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> np.ndarray:
    """Greedy IoU NMS on normalised cxcywh boxes; returns indices to keep."""
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    x1, y1 = boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2
    x2, y2 = boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2
    area = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ix1, iy1 = np.maximum(x1[i], x1[rest]), np.maximum(y1[i], y1[rest])
        ix2, iy2 = np.minimum(x2[i], x2[rest]), np.minimum(y2[i], y2[rest])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def decode_boxes(
    heat: np.ndarray,
    size_map: np.ndarray,
    threshold: float = 0.3,
    max_det: int = 64,
    nms_iou: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `render_targets`: (1,S,S) heat + (2,S,S) size -> boxes, scores.

    Local maxima over a 3x3 window, score threshold, then IoU NMS. The NMS
    matters: a heatmap that has been through a decoder (or a band limit) has
    broad, slightly ragged peaks that produce clusters of adjacent local maxima,
    and without it precision collapses even when every object is found.
    """
    h = heat[0]
    pad = np.pad(h, 1, mode="constant")
    neigh = np.stack(
        [pad[dy:dy + h.shape[0], dx:dx + h.shape[1]]
         for dy in range(3) for dx in range(3)]
    )
    peaks = (h >= neigh.max(0)) & (h >= threshold)
    ys, xs = np.nonzero(peaks)
    if len(ys) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)

    scores = h[ys, xs]
    size = h.shape[0]
    boxes = np.stack([
        (xs + 0.5) / size,
        (ys + 0.5) / size,
        np.exp(size_map[0][ys, xs]),
        np.exp(size_map[1][ys, xs]),
    ], axis=1).astype(np.float32)

    keep = nms(boxes, scores, nms_iou)[:max_det]
    return boxes[keep], scores[keep].astype(np.float32)


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #


def crop_boxes(
    boxes: np.ndarray, x0: int, y0: int, side: int, src_w: int, src_h: int,
    min_visible: float = 0.35,
) -> np.ndarray:
    """Re-express boxes inside a square crop, dropping ones the crop destroys.

    A box is kept when its centre is inside the crop and at least `min_visible`
    of its area survives clipping -- otherwise a two-pixel sliver of leaf would
    be taught to the model as a whole pineapple.
    """
    if len(boxes) == 0:
        return boxes.reshape(0, 4)

    cx, cy, w, h = (boxes[:, i] * s for i, s in
                    ((0, src_w), (1, src_h), (2, src_w), (3, src_h)))
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    cx_in = (cx >= x0) & (cx < x0 + side) & (cy >= y0) & (cy < y0 + side)
    cx1, cy1 = np.clip(x1, x0, x0 + side), np.clip(y1, y0, y0 + side)
    cx2, cy2 = np.clip(x2, x0, x0 + side), np.clip(y2, y0, y0 + side)
    visible = ((cx2 - cx1) * (cy2 - cy1)) / np.maximum(w * h, 1e-6)

    keep = cx_in & (visible >= min_visible)
    cx1, cy1, cx2, cy2 = cx1[keep], cy1[keep], cx2[keep], cy2[keep]
    out = np.stack([
        (cx1 + cx2) / 2 - x0, (cy1 + cy2) / 2 - y0, cx2 - cx1, cy2 - cy1
    ], axis=1) / side
    return out.astype(np.float32)


def dihedral(arr: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Rotate by k*90 degrees then optionally flip, over the last two axes."""
    out = np.rot90(arr, k, axes=(-2, -1))
    return out[..., ::-1] if flip else out


def dihedral_boxes(boxes: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """The same transform applied to normalised cxcywh boxes in a square."""
    if len(boxes) == 0:
        return boxes
    cx, cy, w, h = boxes[:, 0].copy(), boxes[:, 1].copy(), boxes[:, 2].copy(), boxes[:, 3].copy()
    for _ in range(k % 4):  # np.rot90 on (H, W) maps (x, y) -> (y, 1 - x)
        cx, cy, w, h = cy, 1.0 - cx, h, w
    if flip:
        cx = 1.0 - cx
    return np.stack([cx, cy, w, h], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #


class PineappleH5(Dataset):
    """Square crops of aligned RGB + depth + box targets from the packed HDF5.

    Default size is 512, which RAE resizes to 448 internally and DINOv2's
    patch-14 turns into a 32x32 = 1024 token latent. The alternative, 256 ->
    224 -> 16x16 = 256 tokens, is what RAE ships, but `scripts/sweep_heatmap.py`
    shows a 16x16 grid cannot carry the centre heatmap (F1 0.62 against 0.94 at
    32x32), so the box branch drives the choice.

    Two costs come with it, both worth knowing before committing:

    * **Scale augmentation nearly disappears.** Crops must be at least 512 px to
      avoid upsampling, and the stored frame is 544 tall, so the crop side can
      only vary over [512, 544] -- a 1.06x scale range against 2.1x at size=256.
      Translation (448 px horizontally) and the dihedral group are unaffected,
      and a fixed-altitude flight has little natural scale variation anyway, but
      it is a real reduction. Rebuilding the HDF5 at full 1920x1088 would
      restore it at ~41 GB.
    * **The flow model gets 4x the tokens**, on a dataset with only ~2000
      independent scenes. Stage 2 may well prefer the smaller latent even where
      stage 1 does not.

    Returns a dict of tensors:
        rgb        (3, S, S) float32 in [-1, 1]
        depth      (1, S, S) float32 in [-1, 1]
        heat       (1, S, S) float32 in [0, 1]
        size_map   (2, S, S) float32, log-scale box extents
        size_mask  (1, S, S) float32
        has_labels ()        float32, 1.0 when the box targets are real
        boxes      (K, 4)    float32, normalised cxcywh (variable K)
        index      ()        int64, row in the HDF5
    """

    def __init__(
        self,
        h5_path: str | Path,
        split: str,
        size: int = 512,
        min_crop_scale: float | None = None,
        augment: bool | None = None,
        render_box_targets: bool = True,
        sigma_mode: str = "proportional",
        sigma_scale: float = 0.20,
        seed: int = 0,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.h5_path = str(h5_path)
        self.split = split
        self.size = size
        self.augment = (split == "train") if augment is None else augment
        self.render_box_targets = render_box_targets
        self.sigma_mode = sigma_mode
        self.sigma_scale = sigma_scale
        self.seed = seed
        self._h5: h5py.File | None = None

        with h5py.File(self.h5_path, "r") as h5:
            if "split" not in h5:
                raise RuntimeError(
                    f"{self.h5_path} has no split assignment; "
                    "run scripts/make_splits.py first"
                )
            splits = np.array([s.decode() for s in h5["split"][:]])
            self.indices = np.nonzero(splits == split)[0]
            self.src_h, self.src_w = h5["rgb"].shape[1:3]
            self._box_start = h5["box_start"][:]
            self._box_count = h5["box_count"][:]
            self._has_labels = h5["has_labels"][:]

        if self.size > self.src_h:
            raise ValueError(
                f"size={self.size} exceeds the stored frame height {self.src_h}; "
                "crops would be upsampled"
            )

        # A crop smaller than `size` would be upsampled, inventing detail the
        # stored frame does not have, so the smallest crop is pinned to `size`.
        # At size=512 out of 544 stored rows that leaves a scale range of only
        # 1.06x -- see the note in the class docstring.
        floor = self.size / self.src_h
        if min_crop_scale is None:
            self.min_crop_scale = floor
        elif min_crop_scale < floor:
            raise ValueError(
                f"min_crop_scale={min_crop_scale} would crop "
                f"{int(min_crop_scale * self.src_h)} px and upsample it to {self.size}; "
                f"the smallest safe value at size={self.size} is {floor:.3f}"
            )
        else:
            self.min_crop_scale = min_crop_scale

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def h5(self) -> h5py.File:
        if self._h5 is None:  # opened lazily so DataLoader workers get their own
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def _rng(self, i: int) -> np.random.Generator:
        # deterministic for val/test, epoch-varying for train
        if self.augment:
            return np.random.default_rng()
        return np.random.default_rng(self.seed * 1_000_003 + int(self.indices[i]))

    def __getitem__(self, i: int) -> dict:
        row = int(self.indices[i])
        rng = self._rng(i)

        if self.augment:
            side = int(rng.integers(int(self.min_crop_scale * self.src_h), self.src_h + 1))
            x0 = int(rng.integers(0, self.src_w - side + 1))
            y0 = int(rng.integers(0, self.src_h - side + 1))
            k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
        else:
            side = self.src_h  # deterministic centre crop at full height
            x0, y0 = (self.src_w - side) // 2, 0
            k, flip = 0, False

        rgb = self.h5["rgb"][row, y0:y0 + side, x0:x0 + side]           # (s, s, 3)
        depth = self.h5["depth"][row, y0:y0 + side, x0:x0 + side]       # (s, s)

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
        depth_t = torch.from_numpy(np.ascontiguousarray(depth))[None].float()
        if side != self.size:
            mode = dict(mode="bilinear", align_corners=False, antialias=True)
            rgb_t = torch.nn.functional.interpolate(rgb_t[None], self.size, **mode)[0]
            depth_t = torch.nn.functional.interpolate(depth_t[None], self.size, **mode)[0]
        rgb_t = rgb_t.div_(127.5).sub_(1.0)
        depth_t = depth_t.div_(127.5).sub_(1.0)

        s0, s1 = self._box_start[row], self._box_start[row] + self._box_count[row]
        boxes = self.h5["boxes"][s0:s1] if s1 > s0 else np.zeros((0, 4), np.float32)
        boxes = crop_boxes(np.asarray(boxes), x0, y0, side, self.src_w, self.src_h)

        if k or flip:
            rgb_t = torch.from_numpy(np.ascontiguousarray(dihedral(rgb_t.numpy(), k, flip)))
            depth_t = torch.from_numpy(np.ascontiguousarray(dihedral(depth_t.numpy(), k, flip)))
            boxes = dihedral_boxes(boxes, k, flip)

        out = {
            "rgb": rgb_t,
            "depth": depth_t,
            "has_labels": torch.tensor(float(self._has_labels[row])),
            "boxes": torch.from_numpy(boxes),
            "index": torch.tensor(row, dtype=torch.long),
        }
        if self.render_box_targets:
            heat, size_map, size_mask = render_targets(
                boxes, self.size, self.sigma_mode, self.sigma_scale
            )
            out["heat"] = torch.from_numpy(heat)
            out["size_map"] = torch.from_numpy(size_map)
            out["size_mask"] = torch.from_numpy(size_mask)
        return out


def collate(batch: list[dict]) -> dict:
    """Stack everything except `boxes`, which stays a list (ragged per image)."""
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k != "boxes"}
    out["boxes"] = [b["boxes"] for b in batch]
    return out
