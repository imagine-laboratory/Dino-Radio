"""Export the few-shot detection results as Overleaf-ready LaTeX + vector figures.

Writes a self-contained `paper/` directory:

    paper/figures/*.pdf     vector versions of every figure in the PDF report
    paper/tables.tex        booktabs tables, mean +/- sd
    paper/figures.tex       figure environments wrapping the PDFs
    paper/results.tex       \\input's both; drop one line in your document
    paper/README.md         required packages and how to regenerate

Figures are emitted as PDF rather than PNG: they are pure vector, so they stay
sharp at any zoom and add ~40 KB each instead of ~1 MB. The one exception is
the qualitative panel, which contains photographs -- that stays raster.

Seed count
----------
`--seeds N` recomputes every mean, sd and paired test from the first N seeds
stored in the multiseed JSON, so the same command produces a 5-seed or a
30-seed version of the whole paper package. It cannot invent seeds it does not
have; ask for more than were run and it says so.

    python scripts/export_latex.py                # 30 seeds (all that were run)
    python scripts/export_latex.py --seeds 5      # the 5-seed variant
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_multiseed import paired as paired_stats  # noqa: E402
from scripts.fewshot_multiseed import summarise  # noqa: E402
from scripts.make_paper_report import (ENC_STYLE, MODES, fig_label_efficiency,  # noqa: E402
                                       fig_paired_delta, fig_precision_recall,
                                       fig_qualitative, fig_seed_ci,
                                       fig_seed_running, fig_seed_spread)

METRICS = ("f1", "recall", "precision", "count_mae")
TEX_ESC = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}


def esc(s: str) -> str:
    for a, b in TEX_ESC.items():
        s = s.replace(a, b)
    return s


def subset_seeds(d: dict, n: int) -> dict:
    """Recompute summary and paired stats from the first `n` seeds."""
    have = d["seeds"]
    if n > have:
        raise SystemExit(f"--seeds {n} but the JSON only stores {have}; "
                         f"re-run fewshot_multiseed.py --seeds {n} first")
    shots = d["shots"]
    ps = {enc: {m: {s: [x for x in lst if x["seed"] < n] for s, lst in mv.items()}
                for m, mv in encv.items()}
          for enc, encv in d["per_seed"].items()}
    out = dict(d)
    out["seeds"] = n
    out["per_seed"] = ps
    out["summary"] = {enc: summarise(ps[enc], shots, METRICS) for enc in ps}
    names = list(ps)
    out["paired"] = {f"{a}_vs_{b}": paired_stats(ps[a], ps[b], shots, METRICS)
                     for i, a in enumerate(names) for b in names[i + 1:]}
    return out


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #


def tabular(header, rows, align, caption, label, note=None, size=r"\small", star=True):
    """`star` -> table*, i.e. a full-width float.

    Six shot columns of "mean +/- sd" overflow a two-column measure by ~280pt,
    so these are full-width by default. table* degrades to table in a
    single-column document, so this is safe either way.
    """
    env = "table*" if star else "table"
    w = "\n".join([
        rf"\begin{{{env}}}[t]",
        r"  \centering",
        f"  {size}" if size else "",
        r"  \setlength{\tabcolsep}{3pt}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{{align}}}",
        r"    \toprule",
        "    " + " & ".join(header) + r" \\",
        r"    \midrule",
    ])
    body = []
    for r in rows:
        if r is None:
            body.append(r"    \midrule")
        else:
            body.append("    " + " & ".join(r) + r" \\")
    tail = [r"    \bottomrule", r"  \end{tabular}"]
    if note:
        tail.append(rf"  \\[2pt] \parbox{{\linewidth}}{{\footnotesize {note}}}")
    tail += [rf"\end{{{env}}}", ""]
    return "\n".join(x for x in [w] + body + tail if x != "")


def top_n(values, n=3, lower_is_better=False):
    """Keys of the n best entries in {key: value}, ties broken by value order."""
    return {k for k, _ in sorted(values.items(), key=lambda kv: kv[1],
                                 reverse=not lower_is_better)[:n]}


def table_metric(d, key, caption, label, note, n_bold=3):
    shots, SM = d["shots"], d["summary"]
    encs = [e for e in ENC_STYLE if e in SM]
    header = ["Encoder", "Modality"] + [rf"\textbf{{{s}}}" for s in shots]
    # top-n per column, ranked across every encoder x modality row together
    best = {s: top_n({(e, m): SM[e][m][str(s)][key]
                      for e in encs for m, _, _ in MODES},
                     n_bold, lower_is_better=(key == "count_mae"))
            for s in shots}
    rows = []
    for i, e in enumerate(encs):
        if i:
            rows.append(None)
        for j, (m, mlabel, _) in enumerate(MODES):
            cells = []
            for s in shots:
                c = SM[e][m][str(s)]
                if (e, m) in best[s]:
                    txt = rf"\textbf{{{c[key]:.3f}}} $\pm$ {c[f'{key}_sd']:.3f}"
                else:
                    txt = f"{c[key]:.3f} $\\pm$ {c[f'{key}_sd']:.3f}"
                cells.append(txt)
            label_cell = rf"\multirow{{{len(MODES)}}}{{*}}{{{ENC_STYLE[e][2]}}}" if j == 0 else ""
            rows.append([label_cell, esc(mlabel)] + cells)
    align = "ll" + "c" * len(shots)
    # Six columns of "0.750 $\pm$ 0.015" overrun even a full-width float at
    # \small in a tight two-column geometry.
    return tabular(header, rows, align, caption, label, note, size=r"\footnotesize")


def table_paired(d, caption, label):
    shots = d["shots"]
    pair = d["paired"].get("dinov2_vs_radio")
    if pair is None:
        return ""
    header = ["Modality", "Metric"] + [rf"\textbf{{{s}}}" for s in shots]
    rows = []
    for m, mlabel, _ in MODES:
        for key, klab, flip in (("f1", r"$\Delta$F1", 1.0),
                                ("count_mae", r"$\Delta$count", -1.0)):
            cells = []
            for s in shots:
                c = pair[m].get(str(s))
                if c is None:
                    cells.append("--")
                    continue
                v = flip * c[f"d_{key}"]
                p = c[f"d_{key}_p"]
                star = r"$^{*}$" if (p is not None and p < 0.05) else ""
                cells.append(f"{v:+.3f}{star}")
            rows.append([esc(mlabel) if key == "f1" else "", klab] + cells)
        rows.append(None)
    rows = rows[:-1]
    note = (r"Within-seed difference, DINOv2-B $-$ AM-RADIO, over "
            rf"{d['seeds']} paired seeds; both rows oriented so a positive value "
            r"favours DINOv2-B. $^{*}$ marks $p<0.05$ under a two-sided Wilcoxon "
            r"signed-rank test. Pairing is exact: seed $k$ selects the same "
            r"support images for both encoders.")
    return tabular(header, rows, "ll" + "c" * len(shots), caption, label, note)


def table_pr(d, caption, label):
    shots, SM = d["shots"], d["summary"]
    encs = [e for e in ENC_STYLE if e in SM]
    header = ["Encoder", "Modality"] + [rf"\textbf{{{s}}}" for s in shots]
    rows = []
    for i, e in enumerate(encs):
        if i:
            rows.append(None)
        for j, (m, mlabel, _) in enumerate(MODES):
            cells = [f"{SM[e][m][str(s)]['recall']:.2f}\\,/\\,"
                     f"{SM[e][m][str(s)]['precision']:.2f}" for s in shots]
            lc = rf"\multirow{{{len(MODES)}}}{{*}}{{{ENC_STYLE[e][2]}}}" if j == 0 else ""
            rows.append([lc, esc(mlabel)] + cells)
    note = (r"Recall\,/\,precision, mean over "
            rf"{d['seeds']} seeds. RGB trades precision for recall as support "
            r"grows, which leaves F1 flat while count error degrades; depth does "
            r"not make that trade.")
    return tabular(header, rows, "ll" + "c" * len(shots), caption, label, note)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


FIGURES = [
    ("label_efficiency", fig_label_efficiency, True,
     "Label efficiency of the training-free prototype detector. F1 (top row, "
     "higher is better) and counting error (bottom row, lower is better) "
     "against the number of annotated support images, for "
     "three modalities and two frozen encoders. Colour encodes modality, line "
     "style encodes encoder. Both metrics are means over {n} paired random "
     "support draws; the band is the 95\\% confidence interval of the mean. "
     "Performance saturates at roughly four support images.",
     "fig:label-efficiency"),
    ("paired_delta", fig_paired_delta, True,
     "Within-seed difference in F1 between the two encoders, DINOv2-B $-$ "
     "AM-RADIO, with 95\\% confidence intervals over {n} paired seeds. Each row "
     "is one modality at one support size; the marker is the mean of the {n} "
     "per-run differences and the bar is the 95\\% interval on that mean. "
     "Filled markers are significant at $p<0.05$ (two-sided Wilcoxon "
     "signed-rank); a bar crossing zero does not rule out no difference. The "
     "encoders are indistinguishable on RGB beyond four support images, while "
     "DINOv2-B holds a small but consistent advantage on depth.",
     "fig:paired-delta"),
    ("seed_spread", fig_seed_spread, True,
     "Individual run-to-run variation. Each marker is one complete run of the "
     "detector with its own randomly drawn support set ({n} runs per group); "
     "the black bar is their mean. With a single support image the same method "
     "scores anywhere from near zero to 0.8 depending only on which image was "
     "drawn. By four support images the spread has largely closed.",
     "fig:seed-spread"),
    ("seed_running", fig_seed_running, True,
     "Running average of 1-shot F1 as runs accumulate. Each point is the mean "
     "over all runs completed so far. The dashed line marks five runs, the "
     "sample size used in our earlier experiments: the two encoders' curves "
     "cross after that point, so a five-run average reports the opposite "
     "ordering to a {n}-run average.",
     "fig:seed-running"),
    ("seed_ci", fig_seed_ci, True,
     "Half-width of the 95\\% confidence interval on the mean 1-shot F1 against "
     "the number of runs averaged, for both encoders and all three modalities. "
     "The curve is steep below roughly ten runs and flat after twenty, which is "
     "what sets the sample size used throughout this work.",
     "fig:seed-ci"),
    ("precision_recall", fig_precision_recall, True,
     "Recall (solid) and precision (dashed) against support size. As support "
     "grows the RGB detector gains recall and loses precision, so F1 is nearly "
     "unchanged while its counting error worsens. The depth detector keeps both "
     "roughly balanced.",
     "fig:precision-recall"),
    ("qualitative", None, False,
     "Qualitative detections from ten support images, RGB+Depth, with the "
     "identical support set for both encoders. Left: ground-truth boxes. "
     "Centre and right: each encoder's score map (brighter is more crown-like) "
     "with a box at every detected peak. Counts below each panel are hits, "
     "false positives and misses.",
     "fig:qualitative"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("reports/fewshot_multiseed.json"))
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--outdir", type=Path, default=Path("paper"))
    ap.add_argument("--seeds", type=int, default=None,
                     help="use only the first N stored seeds (default: all)")
    ap.add_argument("--no-qual", action="store_true")
    args = ap.parse_args()

    d = json.loads(args.data.read_text())
    if args.seeds is not None:
        d = subset_seeds(d, args.seeds)
    n = d["seeds"]

    figdir = args.outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    print(f"vector figures ({n} seeds):")
    made = []
    for name, fn, vector, cap, lab in FIGURES:
        if fn is None:
            continue
        p = figdir / f"{name}.pdf"
        if fn(d, p, show_title=False) is None:
            print(f"  {p}  (skipped, no data)")
            continue
        made.append(name)
        print(f"  {p}")
    if not args.no_qual:
        # Photographs: keep the raster the PDF report already rendered.
        src = Path("reports/figures/paper_qualitative.png")
        if not src.exists():
            src = fig_qualitative(args.h5, d, figdir / "qualitative.png",
                                  show_title=False)
        else:
            shutil.copy(src, figdir / "qualitative.png")
        made.append("qualitative")
        print(f"  {figdir / 'qualitative.png'}  (raster: contains photographs)")

    # ------------------------------------------------------------- figures.tex
    lines = [f"% Auto-generated by scripts/export_latex.py -- {n} seeds.",
             "% Requires: \\usepackage{graphicx}", ""]
    for name, fn, vector, cap, lab in FIGURES:
        if name not in made:
            continue
        ext = "png" if name == "qualitative" else "pdf"
        star = "*" if name in ("label_efficiency", "qualitative") else ""
        lines += [
            rf"\begin{{figure{star}}}[t]",
            r"  \centering",
            rf"  \includegraphics[width=\linewidth]{{figures/{name}.{ext}}}",
            rf"  \caption{{{cap.format(n=n)}}}",
            rf"  \label{{{lab}}}",
            rf"\end{{figure{star}}}",
            "",
        ]
    (args.outdir / "figures.tex").write_text("\n".join(lines))

    # -------------------------------------------------------------- tables.tex
    meta = next(iter(d["encoders"].values()))
    ladder = ", ".join(f"{a:g}\\%" for a in d.get("areas", [50]))
    common = (rf"Mean $\pm$ standard deviation over {n} random support draws. "
              rf"The prototype is the mean of the unit-normalised prototypes built "
              rf"at a fixed ladder of positive-region sizes ({ladder} of the box "
              rf"area), so no positive-radius is selected on the evaluation set. "
              rf"Evaluated on {meta['n_val_images']} held-out images "
              rf"({meta['n_val_boxes']} boxes). Support images are drawn from "
              r"distinct capture blocks, so $N$ images means $N$ distinct "
              r"viewpoints. Nothing is trained: the only fitted quantities are "
              r"two prototype vectors, a box size and a score threshold, all "
              r"estimated from the support images alone.")
    tex = [f"% Auto-generated by scripts/export_latex.py -- {n} seeds.",
           r"% Requires: \usepackage{booktabs}, \usepackage{multirow}", ""]
    tex.append(table_metric(
        d, "f1",
        rf"Few-shot detection F1 against the number of annotated support images.",
        "tab:f1", common + r" \textbf{Bold} marks the three best cells in each column."))
    tex.append(table_metric(
        d, "count_mae",
        r"Counting error (mean absolute difference between the number of "
        r"detections and the number of annotated crowns, per image) -- the "
        r"quantity a yield-estimation pipeline consumes.",
        "tab:count", common + r" Lower is better; \textbf{bold} marks the three "
        r"best cells in each column. Depth is markedly better at counting than "
        r"RGB even where their F1 is indistinguishable."))
    tex.append(table_paired(
        d, r"Paired encoder comparison, DINOv2-B versus AM-RADIO.", "tab:paired"))
    tex.append(table_pr(
        d, r"Recall and precision behind the F1 numbers in Table~\ref{tab:f1}.",
        "tab:pr"))
    (args.outdir / "tables.tex").write_text("\n".join(tex))

    # ------------------------------------------------------------- results.tex
    (args.outdir / "results.tex").write_text(
        f"% Auto-generated by scripts/export_latex.py -- {n} seeds.\n"
        "% \\input this from your main document, or copy the pieces you want.\n"
        "\\input{tables}\n\\input{figures}\n")

    (args.outdir / "README.md").write_text(f"""# Paper materials — few-shot pineapple detection

Generated by `scripts/export_latex.py` from `reports/fewshot_multiseed.json`
at **{n} seeds**.

## Use in Overleaf

Upload `figures/` and the `.tex` files, then in your preamble:

```latex
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{multirow}}
```

and in the body:

```latex
\\input{{results}}     % everything, or:
\\input{{tables}}
\\input{{figures}}
```

Figures are `figure*` (full width, two-column layouts); change to `figure` if
your document is single-column. `qualitative.png` is raster because it contains
photographs; everything else is vector PDF.

## Regenerating at a different seed count

```bash
python scripts/export_latex.py --seeds 5     # or any N <= what was run
```

Every mean, standard deviation, and significance test is recomputed from the
per-seed values stored in the JSON, so the tables and figures stay consistent
with each other.

## Labels

| label | content |
|---|---|
| `tab:f1` | F1 vs support size, both encoders, three modalities |
| `tab:count` | counting error, same layout |
| `tab:paired` | within-seed encoder difference + Wilcoxon significance |
| `tab:pr` | recall / precision |
| `fig:label-efficiency` | F1 and count error vs support size |
| `fig:paired-delta` | forest plot of the paired encoder difference |
| `fig:seed-sensitivity` | per-seed spread, running mean, interval width |
| `fig:precision-recall` | the precision/recall trade behind flat F1 |
| `fig:qualitative` | example detections |
""")

    print(f"\nwrote {args.outdir}/")
    for f in ("tables.tex", "figures.tex", "results.tex", "README.md"):
        print(f"  {args.outdir / f}")


if __name__ == "__main__":
    main()
