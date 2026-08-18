"""Sensitivity of the few-shot detector to the positive-patch radius, and the
fixed ladder used instead of choosing one.

`patch_labels(..., core=c)` marks a patch positive when it lies within `c * w`
of a box centre in x and `c * h` in y. That is a multiple of the FULL box side
(not the half-side, unlike `margin`), so the positive region spans `2c` of the
box width and `(2c)^2` of its area:

    core 0.15 -> 0.30w x 0.30h ->   9% of the box
    core 0.25 -> 0.50w x 0.50h ->  25%
    core 0.35 -> 0.70w x 0.70h ->  49%
    core 0.50 -> 1.00w x 1.00h -> 100%   (exactly the box)

Unlike the score threshold, this radius cannot be fitted from the support
images, so picking one by validation F1 would select on the evaluation set --
and a split-half check showed that selection is not reliable: the winning value
differs between seed halves, and one encoder's entire apparent gain vanished on
seeds that had no say in the choice.

The reported results therefore do not choose. They average the unit-normalised
prototypes from a fixed 25/50/100%-area ladder (`pyramid_prototype`), which
needs no selection. This script produces the evidence for that decision: the
per-radius sweep plus the ensemble as a final row.

Writes a per-seed JSON and an Overleaf-ready LaTeX table.

    python scripts/core_sweep.py
    python scripts/core_sweep.py --modes rgb depth rgb+depth --shots 4 10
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


def run(enc: str, cores, modes, shots, seeds, h5_path: Path) -> dict:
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
    D = {m: descriptors(rtr, dtr, m) for m in modes}
    V = {m: descriptors(rva, dva, m).flatten(0, 2).numpy() for m in modes}
    shape = (len(rva), grid, grid)

    out = {}
    ladder = [area_to_core(a) for a in (25, 50, 100)]
    lad_lab = {c: np.stack([patch_labels(x, grid, core=c) for x in btr]) for c in ladder}
    for core in list(cores) + ["ensemble"]:
        lab = (None if core == "ensemble"
               else np.stack([patch_labels(x, grid, core=core) for x in btr]))
        for n in shots:
            for seed in range(seeds):
                # identical draw to fewshot_multiseed.py -- paired across cores
                rng = np.random.default_rng(seed)
                bl = rng.permutation(np.unique(tr_block))[:n]
                pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
                sup = [btr[i] for i in pick]
                for m in modes:
                    fl = D[m][pick].flatten(0, 2).numpy()
                    if core == "ensemble":
                        proto = pyramid_prototype(
                            fl, [lad_lab[c][pick].ravel() for c in ladder])
                    else:
                        proto = pyramid_prototype(fl, [lab[pick].ravel()])
                    if proto is None:
                        continue
                    thr = pick_threshold(
                        list((fl @ proto).reshape(len(pick), grid, grid)), sup, min_dist)
                    r = evaluate(list((V[m] @ proto).reshape(shape)), bva, min_dist, thr)
                    out.setdefault(f"{core}|{n}|{m}", []).append(r["f1"])
        tag = core if isinstance(core, str) else f"{core:.2f}"
        print(f"  {enc} core={tag} done", flush=True)
    return out


def latex_table(res, cores, mode, shot, seeds, encs, ladder=(25, 50, 100)) -> str:
    head = ["positive region", r"\% of box area"] + \
           [rf"\textbf{{{ENC_LABEL[e]}}}" for e in encs]
    # run() keys with str(float): 0.5 -> "0.5", not "0.50". Match it.
    keys = [str(c) for c in cores] + ["ensemble"]

    def cell(e, k, bold=False):
        v = np.array(res[e][f"{k}|{shot}|{mode}"])
        m, s = v.mean(), v.std(ddof=1)
        return (rf"\textbf{{{m:.3f}}} $\pm$ {s:.3f}" if bold
                else rf"{m:.3f} $\pm$ {s:.3f}")

    # top three per encoder column, ranked across the single radii and the ensemble
    n_bold = 3
    best = {e: {k for k, _ in sorted(
        ((k, float(np.mean(res[e][f"{k}|{shot}|{mode}"]))) for k in keys),
        key=lambda kv: kv[1], reverse=True)[:n_bold]} for e in encs}
    rows = []
    for c in cores:
        k = str(c)
        rows.append([rf"${2*c:.2f}w \times {2*c:.2f}h$", f"{100*(2*c)**2:.0f}"] +
                    [cell(e, k, k in best[e]) for e in encs])
    rows.append(None)
    lad = ", ".join(f"{a:g}\\%" for a in ladder)
    rows.append([rf"\textbf{{ensemble}} ({lad})", "--"] +
                [cell(e, "ensemble", "ensemble" in best[e]) for e in encs])

    note = (rf"F1 on {MODE_LABEL[mode]} with {shot} support images, mean $\pm$ standard "
            rf"deviation over {seeds} random support draws; the same draws are used for "
            r"every row, so rows are paired. The positive region is a multiple of the "
            r"\emph{full} box side, so it spans $2c$ of the width and $(2c)^2$ of the "
            r"area; the last single row is exactly the annotated box. "
            r"\textbf{Upper rows:} F1 moves by less than 0.02 across a tenfold change "
            r"in labelled area, so the detector is insensitive to this choice -- but "
            r"the best row differs by encoder, and unlike the score threshold this "
            r"radius cannot be fitted from the support images, so choosing one on "
            r"these numbers would select on the evaluation set. \textbf{Last row:} we "
            r"therefore do not choose. All reported results average the "
            r"unit-normalised prototypes from a fixed ladder of radii, which needs no "
            r"selection and lands at or near the top of the range for both encoders. "
            r"\textbf{Bold} marks the three best entries in each encoder column.")
    lines = [r"\begin{table*}[t]", r"  \centering", r"  \small",
             r"  \setlength{\tabcolsep}{5pt}",
             r"  \caption{Positive-patch radius: sensitivity, and the fixed ladder "
             r"used instead of choosing one.}",
             r"  \label{tab:core}",
             r"  \begin{tabular}{lc" + "c" * len(encs) + "}",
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
    ap.add_argument("--cores", type=float, nargs="+",
                    default=[0.15, 0.25, 0.35, 0.45, 0.50])
    ap.add_argument("--modes", nargs="+", default=["rgb+depth"])
    ap.add_argument("--shots", type=int, nargs="+", default=[10])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--encoders", nargs="+", default=["dinov2", "radio"])
    ap.add_argument("--json", type=Path, default=Path("reports/core_sweep.json"))
    ap.add_argument("--tex", type=Path, default=Path("paper/table_core.tex"))
    ap.add_argument("--ladder", type=float, nargs="+", default=[25, 50, 100],
                    help="box-area ladder the ensemble row averages over")
    args = ap.parse_args()

    res = {}
    for enc in args.encoders:
        if not Path(ENCODERS[enc][0]).exists():
            raise SystemExit(f"missing feature cache {ENCODERS[enc][0]}")
        print(f"{enc}:")
        res[enc] = run(enc, args.cores, args.modes, args.shots, args.seeds, args.h5)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"cores": args.cores, "modes": args.modes, "shots": args.shots,
         "seeds": args.seeds, "per_seed": res}, indent=2))

    mode, shot = args.modes[0], args.shots[0]
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text(
        f"% Auto-generated by scripts/core_sweep.py -- {args.seeds} seeds.\n"
        "% Requires: \\usepackage{booktabs}\n\n"
        + latex_table(res, args.cores, mode, shot, args.seeds, args.encoders,
                      ladder=args.ladder))

    print(f"\nF1 on {MODE_LABEL[mode]}, {shot} support images, {args.seeds} seeds")
    print(f"{'core':>6} {'% box area':>11} " +
          "".join(f"{ENC_LABEL[e]:>22}" for e in args.encoders))
    for c in [str(x) for x in args.cores] + ["ensemble"]:
        cells = ""
        for e in args.encoders:
            v = np.array(res[e][f"{c}|{shot}|{mode}"])
            cells += f"{v.mean():15.3f} +-{v.std(ddof=1):.3f}"
        area = "--" if c == "ensemble" else f"{100*(2*float(c))**2:.0f}%"
        print(f"{str(c):>9} {area:>10} {cells}"
              )
    # paired against the default, so the reader sees whether any gap is real
    print(f"\npaired: each single radius minus the ENSEMBLE ({args.seeds} seeds);"
          f" negative means the ensemble won")
    for e in args.encoders:
        base = np.array(res[e][f"ensemble|{shot}|{mode}"])
        for c in args.cores:
            d = np.array(res[e][f"{c}|{shot}|{mode}"]) - base
            mu, h, _ = ci95(d)
            p = wilcoxon_p(d)
            ptxt = "n/a" if p is None else f"{p:.3f}"
            print(f"  {ENC_LABEL[e]:10} c={c:.2f}: {mu:+.3f} +-{h:.3f}  p={ptxt}")
    print(f"\nwrote {args.json}\nwrote {args.tex}")


if __name__ == "__main__":
    main()
