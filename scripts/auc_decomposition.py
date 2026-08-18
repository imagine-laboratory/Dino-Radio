"""Why patch-level AUC does not rank the readout spaces the way detection F1 does.

`proto_tsne.py` reports a global patch AUC: pool every patch from every image,
score it with the prototype margin, and ask how well one global ranking
separates crown from background. SigLIP comes last on that measure yet first on
detection F1, which needs explaining.

The suspicion this script tests: the detector never uses a global ranking. Its
first decoding step is a **local maximum** -- a patch only has to beat its eight
neighbours *inside its own image*. That step is completely invariant to a
per-image offset in the score. So a space whose scores drift up and down from
image to image will look bad globally while behaving perfectly well where the
detector actually looks.

Three numbers per space, all on the validation set, with the prototype built
from a real support draw (seed 0) exactly as the pipeline builds it:

    global AUC      pool all patches, one ranking          <- what proto_tsne reports
    per-image AUC   rank within each image, then average   <- what local maxima see
    between-image   share of score variance explained by the image a patch came
    variance        from, rather than by whether it is crown or background

If the suspicion is right, SigLIP's per-image AUC should be much better than its
global AUC, and its between-image variance share should be high.

    python scripts/auc_decomposition.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (area_to_core, patch_labels,  # noqa: E402
                                       pyramid_prototype)
from scripts.proto_tsne import SPACES, ensure_cache  # noqa: E402


def diagnose(cache: Path, h5_path, mode, areas, shot, seed):
    from sklearn.metrics import roc_auc_score
    from src.data.pineapple import PineappleH5

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    def desc(rgb_t, depth_t, idx=None):
        def norm(t):
            x = (t if idx is None else t[idx]).float()
            x = x.reshape(-1, x.shape[-1])
            return x / (x.norm(dim=1, keepdim=True) + 1e-9)
        if mode == "rgb":
            out = norm(rgb_t)
        elif mode == "depth":
            out = norm(depth_t)
        else:
            out = torch.cat([norm(rgb_t), norm(depth_t)], dim=1)
            out = out / (out.norm(dim=1, keepdim=True) + 1e-9)
        return out.numpy()

    # prototype from a real support draw, exactly as the pipeline does it
    rng = np.random.default_rng(seed)
    bl = rng.permutation(np.unique(tr_block))[:shot]
    pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
    lab_tr = [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
              for a in areas]
    proto = pyramid_prototype(desc(rtr, dtr, pick),
                             [L[pick].ravel() for L in lab_tr])

    # score every validation patch, and label it crown / background
    s = (desc(rva, dva) @ proto).reshape(len(rva), grid * grid)
    lab_va = np.stack([patch_labels(x, grid, core=area_to_core(50)) for x in bva])
    lab_va = lab_va.reshape(len(rva), grid * grid)

    keep = lab_va != -1                      # drop the ambiguous ring
    y_all = (lab_va == 1)

    flat_s, flat_y = s[keep], y_all[keep]
    g_auc = float(roc_auc_score(flat_y, flat_s))

    per, img_id = [], []
    for i in range(len(rva)):
        k = keep[i]
        yi, si = y_all[i][k], s[i][k]
        if yi.sum() >= 1 and (~yi).sum() >= 1:
            per.append(roc_auc_score(yi, si))
        img_id.append(np.full(k.sum(), i))
    img_id = np.concatenate(img_id)

    # variance decomposition: how much of the spread in scores is explained by
    # WHICH IMAGE a patch came from, vs by whether it is crown or background
    tot = flat_s.var()
    img_means = np.array([flat_s[img_id == i].mean() for i in range(len(rva))])
    counts = np.array([(img_id == i).sum() for i in range(len(rva))])
    between_img = float(np.average((img_means - flat_s.mean()) ** 2, weights=counts))
    cls_means = np.array([flat_s[~flat_y].mean(), flat_s[flat_y].mean()])
    w = np.array([(~flat_y).sum(), flat_y.sum()])
    between_cls = float(np.average((cls_means - flat_s.mean()) ** 2, weights=w))

    del b, rtr, dtr, rva, dva
    # cast everything: numpy float32 is not JSON serialisable
    return {"global_auc": float(g_auc), "per_image_auc": float(np.mean(per)),
            "n_img_scored": int(len(per)),
            "var_between_image_pct": float(100 * between_img / tot),
            "var_between_class_pct": float(100 * between_cls / tot)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--mode", default="rgb+depth")
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--json", type=Path, default=Path("reports/auc_decomposition.json"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out, t0 = {}, time.time()
    for key, label, enc, adaptor, cache, res in SPACES:
        print(f"[{label}]", flush=True)
        cache = Path(cache)
        created = ensure_cache(enc, adaptor, cache, args.h5, res, args.batch, dev)
        r = diagnose(cache, args.h5, args.mode, args.areas, args.shot, args.seed)
        r["label"] = label
        out[key] = r
        print(f"    global {r['global_auc']:.3f} | per-image {r['per_image_auc']:.3f} "
              f"| var: image {r['var_between_image_pct']:.1f}% class "
              f"{r['var_between_class_pct']:.1f}%  [{(time.time()-t0)/60:.1f} min]",
              flush=True)
        if created and not args.keep_cache:
            cache.unlink()

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"mode": args.mode, "shot": args.shot, "seed": args.seed, "spaces": out},
        indent=2))
    print(f"\n{'space':22s} {'global':>8s} {'per-img':>8s} {'gain':>7s} "
          f"{'var:img':>8s} {'var:cls':>8s}")
    for k, r in out.items():
        print(f"{r['label']:22s} {r['global_auc']:8.3f} {r['per_image_auc']:8.3f} "
              f"{r['per_image_auc']-r['global_auc']:+7.3f} "
              f"{r['var_between_image_pct']:7.1f}% {r['var_between_class_pct']:7.1f}%")
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
