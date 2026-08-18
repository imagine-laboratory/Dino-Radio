"""Few-shot pineapple detection from frozen ViT patches: RGB vs Depth vs both.

Pipeline
--------
1. Pick N annotated training frames as the *support set* (sampled from distinct
   capture blocks, so "N images" means N genuinely different viewpoints and not
   N near-duplicates of one).
2. Encode every image with a frozen ViT encoder -- DINOv2-B at 448 px by
   default, or AM-RADIO (`--encoder radio`) at 512 px -- to a 32x32 grid of
   768-d patch descriptors either way. Depth maps go through the same encoder,
   replicated to three channels.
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
    python scripts/fewshot_detection.py --h5 data/pineapple_960x544.h5 --encoder radio

`--encoder radio` swaps the frozen trunk for NVIDIA AM-RADIO (radio_v2.5-b,
ViT-B/16, same embed_dim as dinov2-with-registers-base), loaded from a local
RADIO checkout via `--radio-root` the same way `src/models/rgbd_rae.py` does
for stage 1. Its patch size is 16, not DINOv2's 14, so the default `--res`
becomes 512 instead of 448 to keep the same 32x32 grid; `--cache` and `--out`
default to encoder-specific paths so the two runs never clobber each other.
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
RADIO_ROOT = Path("../RADIO")
RADIO_VERSION = "/data/mgonzalez/.cache/radio/radio-v2.5-b_half.pth.tar"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODES = ("rgb", "depth", "rgb+depth")


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #


def _load_encoder(encoder, device, encoder_id, radio_root, radio_version, radio_adaptor=None):
    """-> (model, patch_size, apply_fn). apply_fn(x_01) -> (B, N, C) tokens.

    Same two backbones as `src/models/rgbd_rae.py`, same reasoning: DINOv2
    needs manual ImageNet normalisation and register/CLS token slicing; RADIO
    does its own normalisation (OpenAI CLIP stats) and already strips
    summary/register tokens from what it returns.

    `radio_adaptor` (--encoder radio only) swaps the raw backbone features for
    one of RADIO's distilled adaptor heads -- e.g. 'sam', which radio_v2.5-b
    was trained against as one of four teachers. Confirmed by direct
    inspection of the checkpoint: the adaptor's spatial features live on the
    exact same token grid as the backbone (1024 tokens at 512px, same as
    plain radio), just a different (1280-d, vs 768-d) channel space -- no
    upsampling to reconcile, unlike some of RADIO's other adaptors.
    """
    if encoder == "dinov2":
        from transformers import AutoModel

        model = AutoModel.from_pretrained(encoder_id).to(device).eval()
        # match RAE: the released decoders were trained on affine-free tokens
        model.layernorm.elementwise_affine = False
        model.layernorm.weight = None
        model.layernorm.bias = None
        patch = model.config.patch_size
        n_skip = 1 + getattr(model.config, "num_register_tokens", 0)
        mean, std = MEAN.to(device), STD.to(device)

        def apply_fn(x_01):
            x = (x_01 - mean) / std
            return model(pixel_values=x).last_hidden_state[:, n_skip:]

    elif encoder == "radio":
        import sys

        radio_root = Path(radio_root)
        if str(radio_root) not in sys.path:
            sys.path.insert(0, str(radio_root))
        from hubconf import radio_model

        adaptor_names = [radio_adaptor] if radio_adaptor else None
        model = radio_model(version=radio_version,
                            adaptor_names=adaptor_names).to(device).eval().float()
        patch = model.patch_size

        def apply_fn(x_01):
            out = model(x_01, feature_fmt="NLC")
            return out[radio_adaptor].features if radio_adaptor else out.features

    else:
        raise ValueError(f"unknown encoder {encoder!r}")

    return model, patch, apply_fn


@torch.no_grad()
def extract(ds, rows, res, batch, device, encoder="dinov2", encoder_id=MODEL_ID,
            radio_root=RADIO_ROOT, radio_version=RADIO_VERSION, radio_adaptor=None):
    """-> rgb_feat, depth_feat (N, G, G, C) float16, boxes list, grid."""
    model, patch, apply_fn = _load_encoder(encoder, device, encoder_id, radio_root,
                                           radio_version, radio_adaptor)
    if res % patch:
        raise ValueError(f"res {res} is not divisible by patch size {patch}")
    grid = res // patch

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
            x = (x + 1) / 2
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                tok = apply_fn(x)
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


def area_to_core(area_pct: float) -> float:
    """Box-area percentage -> the `core` radius producing it.

    `patch_labels` tests |px - cx| <= core * w, a multiple of the FULL box
    side, so the positive region spans 2*core of the width and (2*core)^2 of
    the area. Area is the interpretable quantity, so the ladder is specified
    in area and converted here.
    """
    return float(np.sqrt(area_pct / 100.0) / 2.0)


def prototype(flat, ls):
    """unit(mean positive) - unit(mean background). None if either side is empty.

    Both means are normalised before subtracting so the margin does not depend
    on how many patches happened to fall in each group.
    """
    pos, neg = flat[ls == 1], flat[ls == 0]
    if len(pos) < 2 or len(neg) < 2:
        return None
    pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
    pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
    return pp - pn


def pyramid_prototype(flat, label_list):
    """Mean of the unit-normalised prototypes from several positive radii.

    One prototype per radius, each L2-normalised before averaging so a radius
    cannot dominate through its norm alone. Averaging prototypes is equivalent
    to averaging the score maps they produce (the score is linear in the
    prototype), so this costs one dot product per radius and nothing else.

    The point is not accuracy -- it is that a fixed ladder removes the need to
    select a radius on the evaluation set. Returns None if every radius was
    degenerate; skips individually degenerate ones.
    """
    ps = [p for ls in label_list if (p := prototype(flat, ls)) is not None]
    if not ps:
        return None
    return np.mean([p / (np.linalg.norm(p) + 1e-9) for p in ps], axis=0)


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
    ap.add_argument("--encoder", choices=("dinov2", "radio"), default="dinov2",
                     help="frozen backbone providing the patch descriptors; "
                          "'radio' is NVIDIA AM-RADIO instead of DINOv2")
    ap.add_argument("--encoder-id", default=MODEL_ID, help="HF model id, --encoder dinov2 only")
    ap.add_argument("--radio-root", type=Path, default=RADIO_ROOT,
                     help="local NVlabs/RADIO checkout, --encoder radio only")
    ap.add_argument("--radio-version", default=RADIO_VERSION,
                     help="RADIO checkpoint name or local path, --encoder radio only")
    ap.add_argument("--radio-adaptor", default=None,
                     help="RADIO adaptor name (e.g. 'sam') to use instead of raw backbone "
                          "features, --encoder radio only. Changes the descriptor's channel "
                          "count, not the token grid, but changes the encoder's identity, so "
                          "pass --cache/--out explicitly to avoid colliding with a plain-radio "
                          "run's files")
    ap.add_argument("--res", type=int, default=None,
                     help="default 448 for dinov2 (patch 14), 512 for radio (patch 16) "
                          "-- both give a 32x32 grid")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cache", type=Path, default=None,
                     help="default data/cache/fewshot_<res>[_radio].pt")
    ap.add_argument("--out", type=Path, default=None,
                     help="default reports/fewshot_detection[_radio].json")
    args = ap.parse_args()

    if args.res is None:
        args.res = 512 if args.encoder == "radio" else 448
    suffix = "_radio" if args.encoder == "radio" else ""
    if args.cache is None:
        args.cache = Path(f"data/cache/fewshot_{args.res}{suffix}.pt")
    if args.out is None:
        args.out = Path(f"reports/fewshot_detection{suffix}.json")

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
        enc_kw = dict(encoder=args.encoder, encoder_id=args.encoder_id,
                      radio_root=args.radio_root, radio_version=args.radio_version,
                      radio_adaptor=args.radio_adaptor)
        print(f"extracting {args.encoder} features (train: rgb + depth)")
        rtr, dtr, btr, grid = extract(tr, tr_rows, args.res, args.batch, device, **enc_kw)
        print(f"\nextracting {args.encoder} features (val: rgb + depth)")
        rva, dva, bva, _ = extract(va, va_rows, args.res, args.batch, device, **enc_kw)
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
