"""How many box labels do you actually need, given a frozen DINOv2 prior?

The question this answers
-------------------------
Instead of supervising the box branch with all 1635 annotated training frames,
take patch features at annotated pineapple centres as a support set and find
pineapples by feature similarity. Does that work, and how many labels does it
need before it stops improving?

The fit with the rest of the project is better than it first looks: the box
target is already a *centre heatmap*, and a patch-similarity map is exactly
"how pineapple-crown-like is this location". So the similarity map can act
directly as a soft target for the heat channel on unannotated frames -- no
separate detector, no format conversion.

Methods compared, all on frozen DINOv2 patch features (32x32 grid at 448px):

  proto-pos     cosine similarity to the mean positive prototype
  proto-margin  positive similarity minus background similarity
  linear        logistic regression on patch features (a strictly more general
                classifier -- prototypes are its nearest-class-mean special case)
  depth-only    local prominence of the depth channel, using NO labels at all.
                Pineapple crowns sit nearer the camera than the surrounding
                leaves, so this is a free prior that costs nothing to compute.
  linear+depth  logistic regression on [patch features ; depth prominence]

Support sets are sampled **by scene**, not by frame. Sampling frames uniformly
would draw several near-duplicates from the same big scene and report a "10
label" number that really used 3 distinct viewpoints.

Usage
-----
    python scripts/probe_labels.py --h5 data/pineapple_960x544.h5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5  # noqa: E402

MODEL_ID = "facebook/dinov2-with-registers-base"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #


@torch.no_grad()
def extract(ds: PineappleH5, rows: list[int], res: int, batch: int, device: str):
    """-> feats (N, G, G, C) float16, depth (N, G, G) float32, boxes list[(K,4)]."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    patch = model.config.patch_size
    grid = res // patch
    n_reg = getattr(model.config, "num_register_tokens", 0)

    feats, depths, boxes = [], [], []
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        rgb = torch.stack([ds[i]["rgb"] for i in chunk]).to(device)
        dep = torch.stack([ds[i]["depth"] for i in chunk]).to(device)
        for i in chunk:
            boxes.append(ds[i]["boxes"].numpy())

        x = F.interpolate(rgb, res, mode="bilinear", align_corners=False, antialias=True)
        x = ((x + 1) / 2 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(pixel_values=x).last_hidden_state
        tok = out[:, 1 + n_reg:, :]  # drop CLS and registers
        b, t, c = tok.shape
        assert t == grid * grid, f"expected {grid*grid} patch tokens, got {t}"
        feats.append(tok.reshape(b, grid, grid, c).float().cpu().half())

        d = F.adaptive_avg_pool2d(dep, grid)[:, 0]
        depths.append(d.float().cpu())

        print(f"  {min(start + batch, len(rows))}/{len(rows)}", end="\r", flush=True)

    del model
    torch.cuda.empty_cache()
    return torch.cat(feats), torch.cat(depths), boxes, grid


def depth_prominence(depth: torch.Tensor, sigma: int = 5) -> torch.Tensor:
    """Depth minus a blurred copy of itself: how much a location stands proud.

    Uses no labels. Crowns are nearer than the leaf canopy around them, so this
    alone is a usable pineapple prior.
    """
    d = depth[:, None]
    k = 2 * sigma + 1
    blur = F.avg_pool2d(F.pad(d, (sigma,) * 4, mode="reflect"), k, stride=1)
    out = (d - blur)[:, 0]
    flat = out.flatten(1)
    lo = flat.quantile(0.02, dim=1, keepdim=True)
    hi = flat.quantile(0.98, dim=1, keepdim=True)
    return ((flat - lo) / (hi - lo + 1e-6)).clamp(0, 1).view_as(out)


# --------------------------------------------------------------------------- #
# patch labelling
# --------------------------------------------------------------------------- #


def patch_labels(boxes: np.ndarray, grid: int, core: float = 0.35, margin: float = 1.15):
    """+1 for patches near a box centre, 0 for clear background, -1 ambiguous."""
    lab = np.zeros((grid, grid), np.int8)
    if len(boxes) == 0:
        return lab
    ys, xs = np.mgrid[0:grid, 0:grid]
    px, py = (xs + 0.5) / grid, (ys + 0.5) / grid
    for cx, cy, w, h in boxes:
        near = (np.abs(px - cx) <= margin * w / 2) & (np.abs(py - cy) <= margin * h / 2)
        lab[near & (lab == 0)] = -1
        core_m = (np.abs(px - cx) <= core * w) & (np.abs(py - cy) <= core * h)
        if not core_m.any():
            core_m[int(cy * grid) % grid, int(cx * grid) % grid] = True
        lab[core_m] = 1
    return lab


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #


def peaks(score: np.ndarray, min_dist: int, threshold: float, max_n: int = 64):
    """Local maxima with a minimum separation, strongest first."""
    g = score.shape[0]
    pad = np.pad(score, 1, constant_values=-1e9)
    neigh = np.stack([pad[dy:dy + g, dx:dx + g] for dy in range(3) for dx in range(3)])
    cand = (score >= neigh.max(0)) & (score >= threshold)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return np.zeros((0, 2), np.float32)
    order = np.argsort(-score[ys, xs])
    kept: list[tuple[int, int]] = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_dist**2 for ky, kx in kept):
            kept.append((y, x))
        if len(kept) >= max_n:
            break
    return np.array([[(x + 0.5) / g, (y + 0.5) / g] for y, x in kept], np.float32)


def match(pred: np.ndarray, boxes: np.ndarray) -> tuple[int, int, int]:
    """A prediction hits a box if it lands inside it. Greedy, one hit per box."""
    if len(boxes) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(boxes)
    inside = (
        (np.abs(pred[:, None, 0] - boxes[None, :, 0]) <= boxes[None, :, 2] / 2)
        & (np.abs(pred[:, None, 1] - boxes[None, :, 1]) <= boxes[None, :, 3] / 2)
    )
    used = np.zeros(len(boxes), bool)
    tp = 0
    for p in range(len(pred)):
        hit = np.nonzero(inside[p] & ~used)[0]
        if len(hit):
            used[hit[0]] = True
            tp += 1
    return tp, len(pred) - tp, len(boxes) - tp


def evaluate(scores, boxes_list, min_dist, threshold):
    tp = fp = fn = 0
    cerr = []
    for s, b in zip(scores, boxes_list):
        p = peaks(s, min_dist, threshold)
        a, c, d = match(p, b)
        tp, fp, fn = tp + a, fp + c, fn + d
        cerr.append(abs(len(p) - len(b)))
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return {
        "recall": rec,
        "precision": prec,
        "f1": 2 * rec * prec / max(rec + prec, 1e-9),
        "count_mae": float(np.mean(cerr)),
    }


def tune(scores, boxes_list, min_dist):
    """Pick the score threshold on val -- a fixed cosine cut is not comparable
    across methods whose scores live on different scales."""
    best = None
    flat = np.concatenate([s.ravel() for s in scores])
    for q in np.arange(0.80, 0.999, 0.01):
        t = float(np.quantile(flat, q))
        r = evaluate(scores, boxes_list, min_dist, t)
        if best is None or r["f1"] > best[0]["f1"]:
            best = (r, t)
    return best


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--res", type=int, default=448, help="DINOv2 input (448/14 = 32x32 grid)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--supports", type=int, nargs="+",
                    default=[1, 2, 5, 10, 25, 50, 100, 250, 0], help="0 = all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--min-dist-scale", type=float, default=1.0,
                    help="peak separation as a multiple of median object size")
    ap.add_argument("--out", type=Path, default=Path("reports/label_efficiency.json"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"),
                    help="where to cache extracted features; empty string disables")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = PineappleH5(args.h5, "train", size=544, augment=False)
    va = PineappleH5(args.h5, "val", size=544, augment=False)

    with h5py.File(args.h5, "r") as h5:
        group = h5["group"][:]

    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    print(f"annotated: {len(tr_rows)} train, {len(va_rows)} val")

    cache = args.cache / f"dinov2_{args.res}.pt" if args.cache else None
    if cache and cache.exists():
        print(f"loading cached features from {cache}")
        blob = torch.load(cache, weights_only=False)
        ftr, dtr, btr = blob["ftr"], blob["dtr"], blob["btr"]
        fva, dva, bva, grid = blob["fva"], blob["dva"], blob["bva"], blob["grid"]
    else:
        print("extracting DINOv2 features (train)")
        ftr, dtr, btr, grid = extract(tr, tr_rows, args.res, args.batch, device)
        print("\nextracting DINOv2 features (val)")
        fva, dva, bva, _ = extract(va, va_rows, args.res, args.batch, device)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"ftr": ftr, "dtr": dtr, "btr": btr, "fva": fva,
                        "dva": dva, "bva": bva, "grid": grid}, cache)
            print(f"\ncached features to {cache}")
    print(f"\ngrid {grid}x{grid}, dim {ftr.shape[-1]}")

    ptr = depth_prominence(dtr).numpy()
    pva = depth_prominence(dva).numpy()

    # Peak separation, in patch units. Grid-searched on val: the optimum sits at
    # 1.0x the median object size (F1 0.834), and being too permissive is
    # expensive -- 0.6x, which looks like a reasonable guess, costs ~0.09 F1
    # purely by letting two peaks through per pineapple.
    all_wh = np.concatenate([b[:, 2:] for b in bva if len(b)])
    min_dist = max(1, int(round(np.median(all_wh) * grid * args.min_dist_scale)))
    print(f"median object {np.median(all_wh)*grid:.1f} patches -> peak min distance {min_dist}")

    ltr = np.stack([patch_labels(b, grid) for b in btr])
    tr_scenes = np.array([group[tr.indices[i]] for i in tr_rows])

    Xva = F.normalize(fva.float().flatten(0, 2), dim=-1).numpy()
    va_shape = (len(fva), grid, grid)

    results: dict = {}

    # ---- label-free depth baseline -------------------------------------- #
    r, t = tune(list(pva), bva, min_dist)
    results["depth-only (0 labels)"] = {"0": r}
    print(f"\ndepth-only, no labels: F1 {r['f1']:.3f} "
          f"(R {r['recall']:.3f} P {r['precision']:.3f}) count MAE {r['count_mae']:.2f}")

    # ---- label-driven methods ------------------------------------------- #
    header = f"\n{'support':>9} {'scenes':>7} | " + " | ".join(
        f"{m:^28}" for m in ("proto-pos", "proto-margin", "linear", "linear+depth"))
    print(header)
    print(f"{'':>9} {'':>7} | " + " | ".join(
        f"{'F1':>7}{'R':>7}{'P':>7}{'cMAE':>7}" for _ in range(4)))
    print("-" * len(header))

    for n_sup in args.supports:
        per_method: dict[str, list] = {m: [] for m in
                                       ("proto-pos", "proto-margin", "linear", "linear+depth")}
        scenes_used = []
        for seed in range(1 if n_sup == 0 else args.seeds):
            rng = np.random.default_rng(seed)
            if n_sup == 0:
                pick = np.arange(len(tr_rows))
            else:  # sample distinct scenes, then one frame from each
                uniq = rng.permutation(np.unique(tr_scenes))[:n_sup]
                pick = np.array([rng.choice(np.nonzero(tr_scenes == s)[0]) for s in uniq])
            scenes_used.append(len(np.unique(tr_scenes[pick])))

            fs = F.normalize(ftr[pick].float(), dim=-1).flatten(0, 2).numpy()
            ls = ltr[pick].ravel()
            pos, neg = fs[ls == 1], fs[ls == 0]
            if len(pos) < 2 or len(neg) < 2:
                continue

            proto_p = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
            proto_n = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
            per_method["proto-pos"].append(
                tune(list((Xva @ proto_p).reshape(va_shape)), bva, min_dist)[0])
            per_method["proto-margin"].append(
                tune(list((Xva @ (proto_p - proto_n)).reshape(va_shape)), bva, min_dist)[0])

            from sklearn.linear_model import LogisticRegression
            sub = rng.permutation(len(neg))[: max(len(pos) * 3, 100)]
            X = np.concatenate([pos, neg[sub]])
            y = np.concatenate([np.ones(len(pos)), np.zeros(len(sub))])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
            per_method["linear"].append(
                tune(list(clf.decision_function(Xva).reshape(va_shape)), bva, min_dist)[0])

            dsup = ptr[pick].reshape(-1, 1)
            Xd = np.concatenate([
                np.concatenate([pos, dsup[ls == 1]], 1),
                np.concatenate([neg[sub], dsup[ls == 0][sub]], 1),
            ])
            clf_d = LogisticRegression(max_iter=2000, C=1.0).fit(Xd, y)
            Xva_d = np.concatenate([Xva, pva.reshape(-1, 1)], 1)
            per_method["linear+depth"].append(
                tune(list(clf_d.decision_function(Xva_d).reshape(va_shape)), bva, min_dist)[0])

        cells = []
        for m in ("proto-pos", "proto-margin", "linear", "linear+depth"):
            rs = per_method[m]
            if not rs:
                cells.append(f"{'--':>7}{'--':>7}{'--':>7}{'--':>7}")
                continue
            agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            results.setdefault(m, {})[str(n_sup)] = agg
            cells.append(f"{agg['f1']:7.3f}{agg['recall']:7.3f}"
                         f"{agg['precision']:7.3f}{agg['count_mae']:7.2f}")
        label = "all" if n_sup == 0 else str(n_sup)
        print(f"{label:>9} {int(np.mean(scenes_used)):7d} | " + " | ".join(cells), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    print("F1 is centre localisation: a prediction counts when it lands inside a")
    print("ground-truth box. cMAE is per-image count error, the agronomic metric.")


if __name__ == "__main__":
    main()
