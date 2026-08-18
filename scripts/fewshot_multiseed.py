"""Multi-seed few-shot detection sweep over one or more frozen encoders.

`fewshot_detection.py` reports the mean and standard deviation over seeds and
throws the per-seed values away. That is fine for a progress check and useless
for a paper: it cannot produce a confidence interval, and it cannot support a
*paired* comparison between encoders. This script keeps every per-seed number.

Pairing is the reason the comparison here is worth more than two independent
runs. The support set for seed k depends only on the capture-block table and
the seed:

    rng    = np.random.default_rng(seed)
    blocks = rng.permutation(np.unique(tr_block))[:n_shot]
    pick   = [rng.choice(rows_in(b)) for b in blocks]

None of that touches the encoder, so seed k hands DINOv2 and AM-RADIO the
*identical* support images. Encoder differences are therefore measured within
seed, and the seed-to-seed variance -- which is large, because which 1-20
frames you happen to draw matters more than which backbone reads them --
cancels out of the difference. We report both the unpaired per-encoder spread
and the paired difference, because they answer different questions.

Statistics reported per (encoder, mode, shot):
    mean, sd, and a 95% CI over seeds (t-interval)
Statistics reported per (mode, shot) for each encoder pair:
    mean paired difference, its 95% CI, a two-sided Wilcoxon signed-rank test
    (no normality assumption, which F1 over a handful of seeds does not earn),
    and the win/loss/tie count across seeds

Usage
-----
    python scripts/fewshot_multiseed.py --seeds 20
    python scripts/fewshot_multiseed.py --seeds 20 --encoders dinov2 radio

Reads only the feature caches that `fewshot_detection.py` already writes, so it
never touches a GPU and never re-encodes anything.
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
from scripts.fewshot_detection import (  # noqa: E402
    MODES, area_to_core, descriptors, evaluate, patch_labels, pick_threshold,
    pyramid_prototype,
)

# name -> (cache path, human label, the resolution it was encoded at)
ENCODERS = {
    "dinov2": ("data/cache/fewshot_448.pt", "DINOv2-B", 448),
    "radio": ("data/cache/fewshot_512_radio.pt", "AM-RADIO", 512),
    "radio1024": ("data/cache/fewshot_1024_radio.pt", "AM-RADIO 1024px", 1024),
    "radiosam": ("data/cache/fewshot_512_radio_sam.pt", "AM-RADIO + SAM", 512),
}


def t_crit(df: int, conf: float = 0.95) -> float:
    """Two-sided t critical value; falls back to a table if scipy is absent."""
    try:
        from scipy import stats
        return float(stats.t.ppf(0.5 + conf / 2, df))
    except ImportError:
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
                 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
                 19: 2.093, 24: 2.064, 29: 2.045, 39: 2.023, 59: 2.001}
        for k in sorted(table):
            if df <= k:
                return table[k]
        return 1.96


def ci95(v: np.ndarray) -> tuple[float, float, float]:
    """-> (mean, half-width, sd). Half-width is 0 for a single sample."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    m, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    half = t_crit(n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return m, float(half), sd


def wilcoxon_p(d: np.ndarray) -> float | None:
    """Two-sided Wilcoxon signed-rank on paired differences; None if degenerate."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) < 6:          # below this the test has no resolution at alpha=.05
        return None
    try:
        from scipy import stats
        return float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    except ImportError:
        return None


def run_encoder(cache: Path, shots, seeds, h5_path: Path,
                areas=(25, 50, 100), verbose=True) -> dict:
    """Every per-seed metric for one encoder's cached features."""
    from src.data.pineapple import PineappleH5

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    # one label map per rung of the ladder; the prototype is their ensemble
    lab_tr = [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
              for a in areas]

    desc_tr = {m: descriptors(rtr, dtr, m) for m in MODES}
    desc_va = {m: descriptors(rva, dva, m).flatten(0, 2).numpy() for m in MODES}
    va_shape = (len(rva), grid, grid)

    out = {m: {str(s): [] for s in shots} for m in MODES}
    t0 = time.time()
    for n_shot in shots:
        for seed in range(seeds):
            # Identical to fewshot_detection.py's draw, and encoder-independent
            # by construction -- this is what makes the comparison paired.
            rng = np.random.default_rng(seed)
            blocks = rng.permutation(np.unique(tr_block))[:n_shot]
            pick = np.array([rng.choice(np.nonzero(tr_block == bb)[0]) for bb in blocks])

            sup_boxes = [btr[i] for i in pick]
            wh = np.concatenate([x[:, 2:] for x in sup_boxes if len(x)])
            box_wh = wh.mean(0) if len(wh) else all_wh.mean(0)

            for m in MODES:
                flat = desc_tr[m][pick].flatten(0, 2).numpy()
                proto = pyramid_prototype(flat, [L[pick].ravel() for L in lab_tr])
                if proto is None:
                    continue

                sup_scores = list((flat @ proto).reshape(len(pick), grid, grid))
                thr = pick_threshold(sup_scores, sup_boxes, min_dist)
                q = list((desc_va[m] @ proto).reshape(va_shape))
                r = evaluate(q, bva, min_dist, thr)
                r.update(seed=seed, threshold=float(thr), box_wh=box_wh.tolist())
                out[m][str(n_shot)].append(r)
        if verbose:
            f1 = {m: np.mean([x["f1"] for x in out[m][str(n_shot)]]) for m in MODES}
            print(f"    {n_shot:3d}-shot  " + "  ".join(f"{m} {f1[m]:.3f}" for m in MODES)
                  + f"   [{time.time() - t0:.0f}s]", flush=True)
    return {"per_seed": out, "grid": int(grid), "min_dist": int(min_dist),
            "n_val_images": len(rva), "n_val_boxes": int(sum(len(x) for x in bva)),
            "n_train_annotated": len(tr_rows)}


def summarise(per_seed: dict, shots, metrics) -> dict:
    agg = {m: {} for m in per_seed}
    for m in per_seed:
        for s in shots:
            rs = per_seed[m][str(s)]
            if not rs:
                continue
            cell = {"n_seeds": len(rs)}
            for k in metrics:
                mean, half, sd = ci95(np.array([x[k] for x in rs]))
                cell[k] = mean
                cell[f"{k}_sd"] = sd
                cell[f"{k}_ci95"] = half
            agg[m][str(s)] = cell
    return agg


def paired(a: dict, bb: dict, shots, metrics) -> dict:
    """Per-seed differences a - b, matched on seed."""
    out = {m: {} for m in a}
    for m in a:
        for s in shots:
            ra, rb = a[m][str(s)], bb[m][str(s)]
            by_a = {x["seed"]: x for x in ra}
            by_b = {x["seed"]: x for x in rb}
            common = sorted(set(by_a) & set(by_b))
            if not common:
                continue
            cell = {"n_seeds": len(common)}
            for k in metrics:
                # Raw difference. For count_mae lower is better, so a positive
                # value favours `b` there; the report flips the sign when it
                # renders that row rather than storing a pre-flipped number.
                d = np.array([by_a[s_][k] - by_b[s_][k] for s_ in common])
                mean, half, sd = ci95(d)
                cell[f"d_{k}"] = mean
                cell[f"d_{k}_ci95"] = half
                cell[f"d_{k}_sd"] = sd
                cell[f"d_{k}_p"] = wilcoxon_p(d)
                cell[f"d_{k}_wins"] = int((d > 0).sum())
                cell[f"d_{k}_losses"] = int((d < 0).sum())
            out[m][str(s)] = cell
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--encoders", nargs="+", default=["dinov2", "radio"],
                     choices=sorted(ENCODERS))
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100],
                     help="ladder of positive-region sizes as %% of box area; the "
                          "prototype is the mean of the unit-normalised prototype "
                          "from each rung. Fixed a priori, so nothing here is "
                          "selected on the evaluation set. Pass a single value to "
                          "reproduce the old single-radius behaviour")
    ap.add_argument("--out", type=Path, default=Path("reports/fewshot_multiseed.json"))
    args = ap.parse_args()

    metrics = ("f1", "recall", "precision", "count_mae")
    runs, missing = {}, []
    for name in args.encoders:
        cache = Path(ENCODERS[name][0])
        if not cache.exists():
            missing.append(f"{name}: {cache}")
            continue
        print(f"\n{name}  ({ENCODERS[name][1]}, {cache})")
        runs[name] = run_encoder(cache, args.shots, args.seeds, args.h5, args.areas)
    if missing:
        print("\nskipped (no feature cache -- run fewshot_detection.py for these first):")
        for x in missing:
            print("   ", x)
    if not runs:
        raise SystemExit("no encoder had a usable cache")

    doc = {
        "seeds": args.seeds,
        "shots": args.shots,
        "areas": args.areas,
        "cores": [area_to_core(a) for a in args.areas],
        "prototype": ("mean of the unit-normalised prototypes from each rung of the "
                      "area ladder; a fixed ladder means no positive-radius is "
                      "selected on the evaluation set"),
        "pairing": "seed k selects the same support images for every encoder; "
                   "differences are computed within seed",
        "encoders": {n: {"label": ENCODERS[n][1], "res": ENCODERS[n][2],
                         "cache": ENCODERS[n][0],
                         **{k: v for k, v in runs[n].items() if k != "per_seed"}}
                     for n in runs},
        "summary": {n: summarise(runs[n]["per_seed"], args.shots, metrics) for n in runs},
        "per_seed": {n: runs[n]["per_seed"] for n in runs},
    }
    names = list(runs)
    doc["paired"] = {
        f"{a}_vs_{b}": paired(runs[a]["per_seed"], runs[b]["per_seed"], args.shots, metrics)
        for i, a in enumerate(names) for b in names[i + 1:]
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2))
    print(f"\nwrote {args.out}")

    for pair, tab in doc["paired"].items():
        a, b = pair.split("_vs_")
        print(f"\npaired F1, {a} - {b}  (positive favours {a}, {args.seeds} seeds)")
        print(f"{'shots':>6} " + " | ".join(f"{m:^26}" for m in MODES))
        for s in args.shots:
            cells = []
            for m in MODES:
                c = tab[m].get(str(s))
                if c is None:
                    cells.append(f"{'--':^26}")
                    continue
                p = c["d_f1_p"]
                star = "" if p is None else ("*" if p < 0.05 else " ")
                ptxt = "  n/a" if p is None else f"p={p:.3f}"
                cells.append(f"{c['d_f1']:+.3f} +/-{c['d_f1_ci95']:.3f} {ptxt}{star}")
            print(f"{s:6d} " + " | ".join(cells))


if __name__ == "__main__":
    main()
