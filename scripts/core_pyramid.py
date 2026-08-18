"""Multi-scale ("pyramid") prototypes: ensemble several positive-patch radii.

Motivation
----------
`core` controls how much of a labelled box counts as a positive example. Small
radii give a pure but narrow view of the object centre; large radii cover the
whole object but mix in boundary patches that are half background. Picking one
value by validation F1 leaks the evaluation set (see `core_sweep.py`).

An ensemble sidesteps that entirely: fix an a-priori ladder of radii covering
the range, and combine them. Nothing is selected on validation, so nothing has
to be disclosed as tuned. The ladder here is chosen by *box area* -- 25%, 50%
and 100% -- because area is the interpretable quantity:

    area = (2c)^2   ->   c = sqrt(area) / 2
    25%  -> c = 0.2500      centre only, purest
    50%  -> c = 0.3536      roughly the current default
    100% -> c = 0.5000      the whole annotated box

Combination rules
-----------------
Both build one prototype per radius and merge, so decoding and thresholding
are unchanged and the cost is one extra dot product per radius.

`proto`  average the per-radius prototype vectors, each L2-normalised first so
         a radius cannot dominate through its norm alone. Cheapest.
`zscore` score the query with each radius separately, standardise each score
         map using the mean and sd of that radius' scores **on the support
         images**, then average. Handles the fact that different radii produce
         differently-scaled margins. Every statistic still comes from the
         support set, so the protocol stays honest.

A note on why plain score-averaging is not offered: the score is linear in the
prototype, so averaging raw score maps is *identical* to averaging unnormalised
prototypes. It is not a separate method.

    python scripts/core_pyramid.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (descriptors, evaluate, patch_labels,  # noqa: E402
                                       pick_threshold)
from scripts.fewshot_multiseed import ENCODERS, ci95, wilcoxon_p  # noqa: E402

ENC_LABEL = {"dinov2": "DINOv2-B", "radio": "AM-RADIO"}
MODE_LABEL = {"rgb": "RGB", "depth": "Depth", "rgb+depth": "RGB + Depth"}


def area_to_core(area_pct: float) -> float:
    """Box-area fraction -> the `core` radius that produces it."""
    return float(np.sqrt(area_pct / 100.0) / 2.0)


def _prototype(flat, ls):
    """(positive mean - background mean), each unit-normalised. None if degenerate."""
    pos, neg = flat[ls == 1], flat[ls == 0]
    if len(pos) < 2 or len(neg) < 2:
        return None
    pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
    pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
    return pp - pn


def run(enc, areas, modes, shots, seeds, h5_path):
    from src.data.pineapple import PineappleH5

    cores = [area_to_core(a) for a in areas]
    b = torch.load(ENCODERS[enc][0], weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    labs = {c: np.stack([patch_labels(x, grid, core=c) for x in btr]) for c in cores}
    D = {m: descriptors(rtr, dtr, m) for m in modes}
    V = {m: descriptors(rva, dva, m).flatten(0, 2).numpy() for m in modes}
    nva = len(rva)

    out = {}
    for n in shots:
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            bl = rng.permutation(np.unique(tr_block))[:n]
            pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
            sup = [btr[i] for i in pick]
            for m in modes:
                flat = D[m][pick].flatten(0, 2).numpy()
                protos, sup_s, qry_s = [], [], []
                for c in cores:
                    p = _prototype(flat, labs[c][pick].ravel())
                    if p is None:
                        continue
                    protos.append(p)
                    sup_s.append((flat @ p).reshape(len(pick), grid, grid))
                    qry_s.append((V[m] @ p).reshape(nva, grid, grid))
                if not protos:
                    continue

                def record(tag, ss, qq):
                    thr = pick_threshold(list(ss), sup, min_dist)
                    r = evaluate(list(qq), bva, min_dist, thr)
                    out.setdefault(f"{tag}|{n}|{m}", []).append(r["f1"])

                # --- single-radius baselines
                for a, ss, qq in zip(areas, sup_s, qry_s):
                    record(f"area{a:g}", ss, qq)

                # --- ensemble 1: mean of unit-normalised prototypes
                pn_ = [p / (np.linalg.norm(p) + 1e-9) for p in protos]
                pe = np.mean(pn_, axis=0)
                record("ens_proto", (flat @ pe).reshape(len(pick), grid, grid),
                       (V[m] @ pe).reshape(nva, grid, grid))

                # --- ensemble 2: mean of support-standardised score maps.
                # mu/sd come from the SUPPORT scores only -- using query stats
                # would quietly leak the evaluation set.
                zs, zq = [], []
                for ss, qq in zip(sup_s, qry_s):
                    mu, sd = ss.mean(), ss.std() + 1e-9
                    zs.append((ss - mu) / sd)
                    zq.append((qq - mu) / sd)
                record("ens_zscore", np.mean(zs, axis=0), np.mean(zq, axis=0))
        print(f"  {enc} {n}-shot done", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100],
                    help="ladder of box-area percentages")
    ap.add_argument("--modes", nargs="+", default=["rgb", "depth", "rgb+depth"])
    ap.add_argument("--shots", type=int, nargs="+", default=[4, 10])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--encoders", nargs="+", default=["dinov2", "radio"])
    ap.add_argument("--out", type=Path, default=Path("reports/core_pyramid.json"))
    args = ap.parse_args()

    cores = [area_to_core(a) for a in args.areas]
    print("ladder: " + ", ".join(f"{a:g}% area -> core {c:.4f}"
                                 for a, c in zip(args.areas, cores)) + "\n")
    res = {}
    for enc in args.encoders:
        print(f"{enc}:")
        res[enc] = run(enc, args.areas, args.modes, args.shots, args.seeds, args.h5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"areas": args.areas, "cores": cores, "modes": args.modes,
         "shots": args.shots, "seeds": args.seeds, "per_seed": res}, indent=2))

    tags = [f"area{a:g}" for a in args.areas] + ["ens_proto", "ens_zscore"]
    for enc in args.encoders:
        print(f"\n=== {ENC_LABEL[enc]} — F1, mean ± sd over {args.seeds} seeds ===")
        for n in args.shots:
            print(f"  {n}-shot")
            print(f"    {'method':>12} " + "".join(f"{MODE_LABEL[m]:>20}" for m in args.modes))
            for t in tags:
                row = ""
                for m in args.modes:
                    v = np.array(res[enc].get(f"{t}|{n}|{m}", []))
                    row += f"{v.mean():13.3f} ±{v.std(ddof=1):.3f}" if len(v) else f"{'--':>20}"
                print(f"    {t:>12} {row}")
    # paired: does the ensemble beat the best single radius on the same seeds?
    print(f"\npaired vs the best single radius (positive favours the ensemble):")
    for enc in args.encoders:
        for n in args.shots:
            for m in args.modes:
                singles = {a: np.array(res[enc][f"area{a:g}|{n}|{m}"]) for a in args.areas}
                best_a = max(singles, key=lambda a: singles[a].mean())
                for t in ("ens_proto", "ens_zscore"):
                    e = np.array(res[enc][f"{t}|{n}|{m}"])
                    d = e - singles[best_a]
                    mu, h, _ = ci95(d)
                    p = wilcoxon_p(d)
                    ptxt = "n/a" if p is None else f"{p:.3f}"
                    print(f"  {ENC_LABEL[enc]:9} {n:2d}-shot {m:>10} {t:>11} vs "
                          f"best({best_a:g}%): {mu:+.4f} ±{h:.4f}  p={ptxt}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
