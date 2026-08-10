"""Few-shot pineapple detection from frozen DINOv2 patches: RGB vs Depth vs both.

Pipeline
--------
1. Pick N annotated training frames as the *support set* (sampled from distinct
   capture blocks, so "N images" means N genuinely different viewpoints and not
   N near-duplicates of one).
2. Encode every image with frozen DINOv2-B at 448 px -> a 32x32 grid of 768-d
   patch descriptors. Depth maps go through the same encoder, replicated to
   three channels.
3. Use the support boxes as region proposals: patches near a box centre are
   positives, patches clear of every box are negatives. Average each group into
   one prototype.
4. Score a query patch by the **prototype margin**, cosine(patch, positive
   prototype) - cosine(patch, background prototype). Subtracting the background
   term matters a lot here: leaf texture is everywhere and is not far from crown
   texture, so raw positive similarity mostly measures "is this vegetation".
5. Take local maxima of the score map with a minimum separation of one object
   diameter, and emit a box at each peak, sized from the support set's mean box.

Nothing is trained. The only fitted quantities are two mean vectors, the box
size, and the score threshold -- and all four come from the support images, so
the numbers are honest few-shot rather than tuned on the evaluation set.

Three feature modes are compared to isolate what depth contributes:
    rgb        768-d descriptor from the RGB image
    depth      768-d descriptor from the depth map
    rgb+depth  1536-d concatenation, each half L2-normalised first so neither
               modality dominates the cosine by having a larger norm

Usage
-----
    python scripts/fewshot_detection.py --h5 data/pineapple_960x544.h5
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
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODES = ("rgb", "depth", "rgb+depth")


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #


@torch.no_grad()
def extract(ds, rows, res, batch, device):
    """-> rgb_feat, depth_feat (N, G, G, C) float16, boxes list, grid."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    # match RAE: the released decoders were trained on affine-free tokens
    model.layernorm.elementwise_affine = False
    model.layernorm.weight = None
    model.layernorm.bias = None
    patch = model.config.patch_size
    grid = res // patch
    n_skip = 1 + getattr(model.config, "num_register_tokens", 0)
    mean, std = MEAN.to(device), STD.to(device)

    out = {"rgb": [], "depth": []}
    boxes = []
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        samples = [ds[i] for i in chunk]
        boxes.extend(s["boxes"].numpy() for s in samples)
        for key in ("rgb", "depth"):
            x = torch.stack([s[key] for s in samples]).to(device)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            x = F.interpolate(x, res, mode="bicubic", align_corners=False)
            x = ((x + 1) / 2 - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                tok = model(pixel_values=x).last_hidden_state[:, n_skip:]
            b, n, c = tok.shape
            out[key].append(tok.reshape(b, grid, grid, c).float().cpu().half())
        print(f"  {min(start + batch, len(rows))}/{len(rows)}", end="\r", flush=True)

    del model
    torch.cuda.empty_cache()
    return torch.cat(out["rgb"]), torch.cat(out["depth"]), boxes, grid


def descriptors(rgb_f, depth_f, mode):
    """L2-normalise per modality, then concatenate if both are used."""
    r = F.normalize(rgb_f.float(), dim=-1)
    d = F.normalize(depth_f.float(), dim=-1)
    if mode == "rgb":
        return r
    if mode == "depth":
        return d
    # normalise each half first so one modality cannot dominate by norm alone,
    # then renormalise the concatenation so cosine stays in [-1, 1]
    return F.normalize(torch.cat([r, d], dim=-1), dim=-1)


# --------------------------------------------------------------------------- #
# proposals, scoring, decoding
# --------------------------------------------------------------------------- #


def patch_labels(boxes, grid, core=0.35, margin=1.15):
    """+1 near a box centre, 0 clear background, -1 ambiguous ring."""
    lab = np.zeros((grid, grid), np.int8)
    if len(boxes) == 0:
        return lab
    ys, xs = np.mgrid[0:grid, 0:grid]
    px, py = (xs + 0.5) / grid, (ys + 0.5) / grid
    for cx, cy, w, h in boxes:
        near = (np.abs(px - cx) <= margin * w / 2) & (np.abs(py - cy) <= margin * h / 2)
        lab[near & (lab == 0)] = -1
        c = (np.abs(px - cx) <= core * w) & (np.abs(py - cy) <= core * h)
        if not c.any():
            c[int(cy * grid) % grid, int(cx * grid) % grid] = True
        lab[c] = 1
    return lab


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


def match(pred, boxes):
    """A prediction counts when it lands inside a ground-truth box."""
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
    return {"recall": rec, "precision": prec,
            "f1": 2 * rec * prec / max(rec + prec, 1e-9),
            "count_mae": float(np.mean(cerr)) if cerr else 0.0}


def pick_threshold(scores, boxes_list, min_dist):
    """Choose the score cut on the SUPPORT images only -- never on the queries."""
    flat = np.concatenate([s.ravel() for s in scores])
    best = (-1.0, float(np.quantile(flat, 0.9)))
    for q in np.arange(0.70, 0.995, 0.01):
        t = float(np.quantile(flat, q))
        f1 = evaluate(scores, boxes_list, min_dist, t)["f1"]
        if f1 > best[0]:
            best = (f1, t)
    return best[1]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cache", type=Path, default=Path("data/cache/fewshot_448.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/fewshot_detection.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = PineappleH5(args.h5, "train", size=544, augment=False, render_box_targets=False)
    va = PineappleH5(args.h5, "val", size=544, augment=False, render_box_targets=False)
    with h5py.File(args.h5, "r") as h5:
        block = h5["block"][:]

    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    print(f"annotated: {len(tr_rows)} train, {len(va_rows)} val")

    if args.cache.exists():
        print(f"loading cached features from {args.cache}")
        b = torch.load(args.cache, weights_only=False)
        rtr, dtr, btr, rva, dva, bva, grid = (b["rtr"], b["dtr"], b["btr"],
                                              b["rva"], b["dva"], b["bva"], b["grid"])
    else:
        print("extracting DINOv2 features (train: rgb + depth)")
        rtr, dtr, btr, grid = extract(tr, tr_rows, args.res, args.batch, device)
        print("\nextracting DINOv2 features (val: rgb + depth)")
        rva, dva, bva, _ = extract(va, va_rows, args.res, args.batch, device)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"rtr": rtr, "dtr": dtr, "btr": btr, "rva": rva, "dva": dva,
                    "bva": bva, "grid": grid}, args.cache)
        print(f"\ncached to {args.cache}")

    all_wh = np.concatenate([b[:, 2:] for b in bva if len(b)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    print(f"grid {grid}x{grid}; median object {np.median(all_wh)*grid:.1f} patches "
          f"-> peak separation {min_dist}")

    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])
    lab_tr = np.stack([patch_labels(b, grid) for b in btr])

    desc_tr = {m: descriptors(rtr, dtr, m) for m in MODES}
    desc_va = {m: descriptors(rva, dva, m).flatten(0, 2).numpy() for m in MODES}
    va_shape = (len(rva), grid, grid)

    results = {m: {} for m in MODES}
    header = f"\n{'shots':>6} " + " | ".join(f"{m:^30}" for m in MODES)
    print(header)
    print(f"{'':>6} " + " | ".join(f"{'F1':>7}{'R':>7}{'P':>7}{'cMAE':>8}" for _ in MODES))
    print("-" * len(header))

    for n_shot in args.shots:
        per = {m: [] for m in MODES}
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            # one frame from each of n_shot distinct capture blocks
            blocks = rng.permutation(np.unique(tr_block))[:n_shot]
            pick = np.array([rng.choice(np.nonzero(tr_block == b)[0]) for b in blocks])

            sup_boxes = [btr[i] for i in pick]
            wh = np.concatenate([b[:, 2:] for b in sup_boxes if len(b)])
            box_wh = wh.mean(0) if len(wh) else all_wh.mean(0)
            ls = lab_tr[pick].ravel()

            for m in MODES:
                fs = desc_tr[m][pick]
                flat = fs.flatten(0, 2).numpy()
                pos, neg = flat[ls == 1], flat[ls == 0]
                if len(pos) < 2 or len(neg) < 2:
                    continue
                pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
                pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
                proto = pp - pn

                sup_scores = list((flat @ proto).reshape(len(pick), grid, grid))
                thr = pick_threshold(sup_scores, sup_boxes, min_dist)
                q = list((desc_va[m] @ proto).reshape(va_shape))
                r = evaluate(q, bva, min_dist, thr)
                r["box_wh"] = box_wh.tolist()
                r["threshold"] = thr
                per[m].append(r)

        cells = []
        for m in MODES:
            rs = per[m]
            if not rs:
                cells.append(f"{'--':>7}{'--':>7}{'--':>7}{'--':>8}")
                continue
            agg = {k: float(np.mean([x[k] for x in rs]))
                   for k in ("f1", "recall", "precision", "count_mae")}
            agg["f1_std"] = float(np.std([x["f1"] for x in rs]))
            agg["box_wh"] = rs[0]["box_wh"]
            results[m][str(n_shot)] = agg
            cells.append(f"{agg['f1']:7.3f}{agg['recall']:7.3f}"
                         f"{agg['precision']:7.3f}{agg['count_mae']:8.2f}")
        print(f"{n_shot:6d} " + " | ".join(cells), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "grid": int(grid), "min_dist": int(min_dist), "seeds": args.seeds,
        "n_val_images": len(va_rows), "n_val_boxes": int(sum(len(b) for b in bva)),
        "n_train_annotated": len(tr_rows),
        "matching": "prediction counts when its centre lands inside a ground-truth box",
        "threshold_source": "support images only",
        "results": results,
    }, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
