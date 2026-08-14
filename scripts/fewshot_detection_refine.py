"""Crop-and-recount refinement: try to un-merge adjacent crowns.

Motivation, from the RADIO-vs-DINOv2 detection report: the detector's one
persistent failure mode is two adjacent crowns collapsing into a single
detection on the coarse 32x32 grid. The 1024px-resolution ablation tested
whether a finer *global* grid fixes this and found essentially no effect --
the qualitative panel showed near-identical hit/false/miss counts at 512px
and 1024px. That is informative: the bottleneck is not "not enough tokens
overall."

The actual mechanism is `peaks()`'s non-max suppression: it keeps the
highest-scoring local maximum and discards every other candidate within
`min_dist` of it, whether or not a second real object is sitting there. This
script targets that mechanism directly rather than throwing more global
resolution at the problem:

  1. Run the normal calibrated detector (labeled-patch prototype, same as
     the main report) and get its usual output, PLUS -- via the new
     `peaks_with_suppressed()` -- every candidate NMS discarded for being
     too close to an already-kept peak.
  2. For each kept peak with a nearby suppressed candidate (farther than
     `min_dist` would allow as noise, closer than would be an unrelated
     object -- a deliberately narrow band), crop a small window around the
     pair from the *original* (544px) image, upsample it to RADIO's normal
     input resolution, and re-score just that crop. Zooming into a small
     region spreads the same real pixels over many more tokens than the
     whole-image pass did locally, which is a real (if modest, since the
     source frames cap out at 544px -- there is no re-inventing detail
     beyond that) increase in tokens-per-object for exactly the ambiguous
     spot, unlike the global 1024px pass which spread extra tokens evenly
     over the whole image including all the parts that were never
     ambiguous.
  3. Confirm the split only if the suppressed candidate's location is a
     DIFFERENT connected component than the kept peak's, in the finer local
     score map thresholded at the calibrated cut -- not merely "also above
     threshold" (v1 of this script did that, and it over-triggered badly:
     F1 0.749 -> 0.61, because a single true object's own score map has a
     smooth halo, and a point-sample near a true positive very often lands
     above threshold too without being a separate object). Ground-truth
     boxes here are heterogeneous -- crown-only, crown+body, body-only -- so
     a single global size estimate used to gate the confirmation is
     mis-calibrated in both directions. Connected-component membership sizes
     each detection by its own actual local footprint instead of a global
     guess: two cells belong to the same object if a contiguous
     above-threshold region connects them, whatever that object's real
     extent happens to be.

Two variants of the fine-pass score, both using the SAME globally-fit
prototype (no extra images spent, no re-fitting):

  backbone   the RAE-style RGB+depth labeled-patch prototype re-applied to
             the crop's own backbone features.
  text       the SigLIP caption prototype from
             `fewshot_detection_text_proto.py`, RGB only, free of any
             additional labels.

Usage
-----
    python scripts/fewshot_detection_refine.py --h5 data/pineapple_960x544.h5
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
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5  # noqa: E402
from scripts.fewshot_detection import (  # noqa: E402
    RADIO_ROOT, RADIO_VERSION, descriptors, match, patch_labels,
    peaks_with_suppressed, pick_threshold,
)
from scripts.fewshot_detection_text_proto import text_prototype  # noqa: E402


@torch.no_grad()
def crop_and_score(model, rgb_full, depth_full, box, crop_res, device,
                   backbone_proto, siglip_proto):
    """`box` = (x0, y0, x1, y1) normalised crop window into the 544px image.

    Returns (backbone_score_grid, siglip_score_grid, grid) for the crop, or
    (None, None, None) if the crop is degenerate.
    """
    x0, y0, x1, y1 = box
    s = rgb_full.shape[-1]
    px0, py0, px1, py1 = int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s)
    px1, py1 = max(px1, px0 + 4), max(py1, py0 + 4)
    if px1 - px0 < 4 or py1 - py0 < 4:
        return None, None, None

    def prep(full):
        crop = full[:, py0:py1, px0:px1].unsqueeze(0).to(device)
        crop = F.interpolate(crop, crop_res, mode="bicubic", align_corners=False)
        return (crop + 1) / 2  # -> [0, 1]

    rgb01 = prep(rgb_full)
    patch = model.patch_size
    grid = crop_res // patch

    out = model(rgb01, feature_fmt="NLC")
    backbone_tok = out["backbone"].features if isinstance(out, dict) else out.features
    siglip_tok = out["siglip"].features if isinstance(out, dict) else None

    backbone_score = None
    if backbone_proto is not None:
        depth01 = prep(depth_full.repeat(3, 1, 1) if depth_full.shape[0] == 1 else depth_full)
        depth_out = model(depth01, feature_fmt="NLC")
        depth_tok = depth_out["backbone"].features if isinstance(depth_out, dict) else depth_out.features
        rgb_g = backbone_tok.reshape(1, grid, grid, -1).float().cpu()
        d_g = depth_tok.reshape(1, grid, grid, -1).float().cpu()
        desc = descriptors(rgb_g, d_g, "rgb+depth")[0].numpy()
        backbone_score = desc @ backbone_proto

    siglip_score = None
    if siglip_proto is not None and siglip_tok is not None:
        desc = F.normalize(siglip_tok[0].float(), dim=-1).cpu().numpy()
        siglip_score = (desc.reshape(grid, grid, -1) @ siglip_proto)

    return backbone_score, siglip_score, grid


def confirm_split(fine, thr, kept_xy, sup_xy, box, cg):
    """True if the suppressed candidate is a genuinely separate object.

    "Separate" means: foreground (>= thr) at the finer local resolution, AND
    in a DIFFERENT connected component than the kept peak -- not just also
    above threshold, which a true positive's own smooth score halo satisfies
    constantly and is what made v1 of this script over-split. Connectivity
    sizes the decision by each object's own local footprint instead of a
    fixed global guess, which is the point: this dataset's boxes are
    heterogeneous (crown-only vs crown+body vs body-only), so no single
    fixed size is right for all of them.
    """
    x0, y0, x1, y1 = box

    def to_cell(xy):
        lx = (xy[0] - x0) / max(x1 - x0, 1e-6)
        ly = (xy[1] - y0) / max(y1 - y0, 1e-6)
        return int(np.clip(lx * cg, 0, cg - 1)), int(np.clip(ly * cg, 0, cg - 1))

    binary = fine >= thr
    labeled, _ = label(binary, structure=np.ones((3, 3)))  # 8-connectivity
    kx, ky = to_cell(kept_xy)
    sx, sy = to_cell(sup_xy)
    lab_kept, lab_sup = labeled[ky, kx], labeled[sy, sx]
    if lab_sup == 0:
        return False  # not foreground even at fine resolution
    if lab_kept == 0:
        # kept peak itself didn't re-confirm as foreground right at the crop's
        # threshold boundary -- fall back to "is the candidate foreground at all"
        return True
    return lab_kept != lab_sup


def refine(kept, suppressed, min_dist, grid, near_factor_lo, near_factor_hi):
    """Pair each kept peak with its nearest not-yet-claimed suppressed
    candidate in the near-miss band [near_factor_lo, near_factor_hi] *
    min_dist (grid units). Returns list of (kept_idx, suppressed_idx or None).
    """
    if len(kept) == 0 or len(suppressed) == 0:
        return [(i, None) for i in range(len(kept))]
    kg = kept * grid
    sg = suppressed * grid
    d = np.sqrt(((kg[:, None] - sg[None]) ** 2).sum(-1))
    lo, hi = near_factor_lo * min_dist, near_factor_hi * min_dist
    band = (d >= lo) & (d <= hi)
    claimed = set()
    pairs = []
    for i in np.argsort(d.min(axis=1) if d.shape[1] else []):
        row = np.where(band[i])[0]
        row = [j for j in row if j not in claimed]
        if row:
            j = row[np.argmin(d[i, row])]
            claimed.add(j)
            pairs.append((i, j))
        else:
            pairs.append((i, None))
    pairs.sort(key=lambda p: p[0])
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/fewshot_512_radio.pt"),
                     help="cached RADIO backbone features from fewshot_detection.py --encoder radio")
    ap.add_argument("--n-shot", type=int, default=10, help="single representative shot count")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--crop-res", type=int, default=256, help="RADIO input size for crops (multiple of 16)")
    ap.add_argument("--near-lo", type=float, default=1.0, help="near-miss band lower bound, x min_dist")
    ap.add_argument("--near-hi", type=float, default=3.0,
                     help="near-miss band upper bound, x min_dist -- wider than v1 (2.0x) is now "
                          "safe because confirm_split's connectivity check, not this band, carries "
                          "the precision burden; this only gates which candidates are worth a crop")
    ap.add_argument("--margin", type=float, default=0.6, help="crop margin, x median object width")
    ap.add_argument("--radio-root", type=Path, default=RADIO_ROOT)
    ap.add_argument("--radio-version", default=RADIO_VERSION)
    ap.add_argument("--out", type=Path, default=Path("reports/fewshot_detection_refine.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    va = PineappleH5(args.h5, "val", size=544, augment=False, render_box_targets=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    with h5py.File(args.h5, "r") as h5:
        block = h5["block"][:]
    tr = PineappleH5(args.h5, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    print(f"loading cached RADIO backbone features from {args.cache}")
    b = torch.load(args.cache, weights_only=False)
    rtr, dtr, btr, rva, dva, bva, grid = (b["rtr"], b["dtr"], b["btr"], b["rva"],
                                          b["dva"], b["bva"], b["grid"])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    median_wh = np.median(all_wh, axis=0)
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    print(f"grid {grid}x{grid}, min_dist {min_dist} cells, median object {median_wh}")

    print("loading RADIO (+siglip adaptor) for the crop-rescore pass")
    sys.path.insert(0, str(args.radio_root))
    from hubconf import radio_model
    model = radio_model(version=args.radio_version, adaptor_names=["siglip"]).to(device).eval().float()

    print("building the SigLIP text prototype (unchanged from fewshot_detection_text_proto.py)")
    siglip_proto = text_prototype(model, "siglip", device)

    desc_va = descriptors(rva, dva, "rgb+depth").flatten(0, 2).numpy()
    va_shape = (len(rva), grid, grid)

    variants = {"baseline": [], "backbone_refine": [], "text_refine": []}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        blocks = rng.permutation(np.unique(tr_block))[:args.n_shot]
        pick = np.array([rng.choice(np.nonzero(tr_block == bb)[0]) for bb in blocks])
        sup_boxes = [btr[i] for i in pick]

        fs = descriptors(rtr, dtr, "rgb+depth")[pick].flatten(0, 2).numpy()
        ls = np.stack([patch_labels(x, grid) for x in btr])[pick].ravel()
        pos, neg = fs[ls == 1], fs[ls == 0]
        pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
        pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
        backbone_proto = pp - pn

        sup_scores = list((fs @ backbone_proto).reshape(len(pick), grid, grid))
        thr = pick_threshold(sup_scores, sup_boxes, min_dist)
        q = (desc_va @ backbone_proto).reshape(va_shape)

        for variant in variants:
            tp = fp = fn = 0
            cerr = []
            for k in range(len(rva)):
                score = q[k]
                kept, suppressed = peaks_with_suppressed(score, min_dist, thr)
                if variant == "baseline" or len(kept) == 0:
                    pred = kept
                else:
                    pairs = refine(kept, suppressed, min_dist, grid, args.near_lo, args.near_hi)
                    out_pts = []
                    rgb_full = va[va_rows[k]]["rgb"]
                    depth_full = va[va_rows[k]]["depth"]
                    for ki, si in pairs:
                        out_pts.append(kept[ki])
                        if si is None:
                            continue
                        p_kept, p_sup = kept[ki], suppressed[si]
                        xlo, xhi = sorted([p_kept[0], p_sup[0]])
                        ylo, yhi = sorted([p_kept[1], p_sup[1]])
                        mx, my = args.margin * median_wh[0], args.margin * median_wh[1]
                        box = (max(0.0, xlo - mx), max(0.0, ylo - my),
                              min(1.0, xhi + mx), min(1.0, yhi + my))
                        bb_score, sl_score, cg = crop_and_score(
                            model, rgb_full, depth_full, box, args.crop_res, device,
                            backbone_proto if variant == "backbone_refine" else None,
                            siglip_proto if variant == "text_refine" else None)
                        if cg is None:
                            continue
                        fine = bb_score if variant == "backbone_refine" else sl_score
                        if fine is None:
                            continue
                        # text-prototype threshold is not on the same scale as the
                        # backbone's calibrated `thr` -- for the text variant, binarise
                        # at the crop's own zero-crossing (>0), the same convention as
                        # fewshot_detection_text_proto's 0-shot arm.
                        confirm_thr = thr if variant == "backbone_refine" else 0.0
                        if confirm_split(fine, confirm_thr, p_kept, p_sup, box, cg):
                            out_pts.append(p_sup)
                    pred = np.array(out_pts, np.float32) if out_pts else np.zeros((0, 2), np.float32)

                a, c, d_ = match(pred, bva[k])
                tp, fp, fn = tp + a, fp + c, fn + d_
                cerr.append(abs(len(pred) - len(bva[k])))
            rec = tp / max(tp + fn, 1)
            prec = tp / max(tp + fp, 1)
            variants[variant].append({
                "recall": rec, "precision": prec,
                "f1": 2 * rec * prec / max(rec + prec, 1e-9),
                "count_mae": float(np.mean(cerr)) if cerr else 0.0,
            })
        print(f"  seed {seed} done", flush=True)

    results = {}
    print(f"\n{'variant':>18}  {'F1':>7}{'R':>7}{'P':>7}{'cMAE':>8}")
    for variant, rs in variants.items():
        agg = {k: float(np.mean([x[k] for x in rs])) for k in ("f1", "recall", "precision", "count_mae")}
        agg["f1_std"] = float(np.std([x["f1"] for x in rs]))
        results[variant] = agg
        print(f"{variant:>18}  {agg['f1']:7.3f}{agg['recall']:7.3f}{agg['precision']:7.3f}{agg['count_mae']:8.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "n_shot": args.n_shot, "seeds": args.seeds, "grid": int(grid), "min_dist": int(min_dist),
        "crop_res": args.crop_res, "near_lo": args.near_lo, "near_hi": args.near_hi,
        "margin": args.margin, "mode": "rgb+depth (baseline/backbone_refine), rgb (text_refine)",
        "results": results,
    }, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
