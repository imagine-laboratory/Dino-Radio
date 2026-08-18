"""Compare SAM-mask support labelling against the box-rectangle ladder.

Same detector, same seeds, same everything downstream -- the only change is how
support patches are turned into positive/background examples:

    box ladder   the fixed 25/50/100%-of-box-area rectangles, averaged
                 (`pyramid_prototype`, what the main results use)
    box single   one rectangle at 50% of box area, for reference
    SAM mask     SAM ViT-H prompted with each annotated box returns a per-object
                 mask; a patch is positive when >= `pos_frac` of it lies inside
                 a mask (`sam_patch_labels.py`)
    SAM + ladder the mask prototype averaged with the box-ladder prototype

The question is whether an actual object outline beats a rectangle. It should
in principle: this dataset's boxes are heterogeneous (crown-only, crown+body,
body-only) and a crown is not rectangular, so every rectangle admits some leaf
into the positive set.

Note what this does and does not cost. SAM runs only on the handful of *support*
images, never on the query images, so it does not change inference -- but it
does add a large segmentation model to the labelling step, which matters if the
selling point is "no training and a frozen backbone".

    python scripts/sam_vs_box_table.py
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
from scripts.fewshot_detection import (area_to_core, descriptors, evaluate,  # noqa: E402
                                       patch_labels, pick_threshold,
                                       pyramid_prototype)
from scripts.fewshot_multiseed import ENCODERS, ci95, wilcoxon_p  # noqa: E402

ENC_LABEL = {"dinov2": "DINOv2-B", "radio": "AM-RADIO"}
MODE_LABEL = {"rgb": "RGB", "depth": "Depth", "rgb+depth": "RGB + Depth"}
METHODS = [
    ("box50", r"Box rectangle (50\% area)"),
    ("ladder", r"Box ladder (25/50/100\%)"),
    ("sam", r"SAM mask"),
    ("sam+ladder", r"SAM mask $+$ box ladder"),
]


def run(enc, sam_labels, modes, shots, seeds, h5_path, ladder=(25, 50, 100)):
    from src.data.pineapple import PineappleH5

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
    lad = [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
           for a in ladder]
    box50 = np.stack([patch_labels(x, grid, core=area_to_core(50)) for x in btr])
    D = {m: descriptors(rtr, dtr, m) for m in modes}
    V = {m: descriptors(rva, dva, m).flatten(0, 2).numpy() for m in modes}
    shape = (len(rva), grid, grid)

    out = {}
    for n in shots:
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            bl = rng.permutation(np.unique(tr_block))[:n]
            pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
            sup = [btr[i] for i in pick]
            for m in modes:
                fl = D[m][pick].flatten(0, 2).numpy()
                sets = {
                    "box50": [box50[pick].ravel()],
                    "ladder": [L[pick].ravel() for L in lad],
                    "sam": [sam_labels[pick].ravel()],
                    "sam+ladder": [sam_labels[pick].ravel()]
                                  + [L[pick].ravel() for L in lad],
                }
                for tag, label_list in sets.items():
                    proto = pyramid_prototype(fl, label_list)
                    if proto is None:
                        continue
                    thr = pick_threshold(
                        list((fl @ proto).reshape(len(pick), grid, grid)), sup, min_dist)
                    r = evaluate(list((V[m] @ proto).reshape(shape)), bva, min_dist, thr)
                    out.setdefault(f"{tag}|{n}|{m}", []).append(r["f1"])
        print(f"  {enc} {n}-shot done", flush=True)
    return out


def latex_table(res, modes, shot, seeds, encs, extra_note="") -> str:
    keys = [k for k, _ in METHODS]
    best = {(e, m): {k for k, _ in sorted(
        ((k, float(np.mean(res[e][f"{k}|{shot}|{m}"]))) for k in keys),
        key=lambda kv: kv[1], reverse=True)[:1]} for e in encs for m in modes}
    head = ["Encoder", "Support labelling"] + [rf"\textbf{{{MODE_LABEL[m]}}}" for m in modes]
    rows = []
    for i, e in enumerate(encs):
        if i:
            rows.append(None)
        for j, (k, klabel) in enumerate(METHODS):
            cells = []
            for m in modes:
                v = np.array(res[e][f"{k}|{shot}|{m}"])
                mu, sd = v.mean(), v.std(ddof=1)
                cells.append(rf"\textbf{{{mu:.3f}}} $\pm$ {sd:.3f}"
                             if k in best[(e, m)] else rf"{mu:.3f} $\pm$ {sd:.3f}")
            lc = (rf"\multirow{{{len(METHODS)}}}{{*}}{{{ENC_LABEL[e]}}}" if j == 0 else "")
            rows.append([lc, klabel] + cells)
    note = (rf"F1 with {shot} support images, mean $\pm$ standard deviation over "
            rf"{seeds} random support draws; the same draws are used for every row, "
            r"so rows are paired. Only the way support patches are turned into "
            r"positive examples changes -- the descriptors, prototype margin, "
            r"peak decoding and support-fitted threshold are identical throughout. "
            r"SAM (ViT-H) is prompted with each annotated support box and returns a "
            r"per-object mask; a patch is positive when at least half its area "
            r"falls inside a mask. SAM sees only the handful of support images and "
            r"never a query image, so inference cost is unchanged. "
            r"\textbf{Bold} marks the best row per column. " + extra_note)
    lines = [r"\begin{table*}[t]", r"  \centering", r"  \small",
             r"  \setlength{\tabcolsep}{5pt}",
             r"  \caption{Segmentation masks versus box rectangles for labelling "
             r"support patches.}",
             r"  \label{tab:sam}",
             r"  \begin{tabular}{ll" + "c" * len(modes) + "}",
             r"    \toprule",
             "    " + " & ".join(head) + r" \\",
             r"    \midrule"]
    for r in rows:
        lines.append(r"    \midrule" if r is None else "    " + " & ".join(r) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              rf"  \\[2pt] \parbox{{\linewidth}}{{\footnotesize {note}}}",
              r"\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--sam-labels", type=Path,
                    default=Path("data/cache/sam_patch_labels_train.npz"))
    ap.add_argument("--modes", nargs="+", default=["rgb", "depth", "rgb+depth"])
    ap.add_argument("--shots", type=int, nargs="+", default=[4, 10])
    ap.add_argument("--table-shot", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--encoders", nargs="+", default=["dinov2", "radio"])
    ap.add_argument("--json", type=Path, default=Path("reports/sam_vs_box.json"))
    ap.add_argument("--tex", type=Path, default=Path("paper/table_sam.tex"))
    args = ap.parse_args()

    z = np.load(args.sam_labels)
    sam_labels = z["labels"]
    print(f"SAM labels {sam_labels.shape}, "
          f"{(sam_labels == 1).sum(1).sum(1).mean():.1f} positive patches/image\n")

    res = {}
    for enc in args.encoders:
        print(f"{enc}:")
        res[enc] = run(enc, sam_labels, args.modes, args.shots, args.seeds, args.h5)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"modes": args.modes, "shots": args.shots, "seeds": args.seeds,
         "methods": [k for k, _ in METHODS], "per_seed": res}, indent=2))

    print(f"\nF1, {args.table_shot} support images, {args.seeds} seeds")
    for enc in args.encoders:
        print(f"  {ENC_LABEL[enc]}")
        print(f"    {'labelling':>14} " + "".join(f"{MODE_LABEL[m]:>20}" for m in args.modes))
        for k, _ in METHODS:
            row = ""
            for m in args.modes:
                v = np.array(res[enc][f"{k}|{args.table_shot}|{m}"])
                row += f"{v.mean():13.3f} ±{v.std(ddof=1):.3f}"
            print(f"    {k:>14} {row}")
    print(f"\npaired: SAM minus box ladder ({args.seeds} seeds)")
    for enc in args.encoders:
        for m in args.modes:
            a = np.array(res[enc][f"sam|{args.table_shot}|{m}"])
            b = np.array(res[enc][f"ladder|{args.table_shot}|{m}"])
            mu, h, _ = ci95(a - b)
            p = wilcoxon_p(a - b)
            ptxt = "n/a" if p is None else f"{p:.3f}"
            print(f"  {ENC_LABEL[enc]:9} {m:>10}: {mu:+.4f} ±{h:.4f}  p={ptxt}")

    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text(
        f"% Auto-generated by scripts/sam_vs_box_table.py -- {args.seeds} seeds.\n"
        "% Requires: \\usepackage{booktabs}, \\usepackage{multirow}\n\n"
        + latex_table(res, args.modes, args.table_shot, args.seeds, args.encoders))
    print(f"\nwrote {args.json}\nwrote {args.tex}")


if __name__ == "__main__":
    main()
