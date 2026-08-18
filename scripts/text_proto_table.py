"""LaTeX table for the caption-derived (zero-shot) RADIO prototype.

Reads `reports/fewshot_detection_radio_text.json` (produced by
`fewshot_detection_text_proto.py`) and, for reference, the labelled-patch
numbers from `reports/fewshot_multiseed.json`.

The point of the table is the 0-shot column: a prototype built only from
sentences describing what a pineapple crown looks like from above, which never
touches an image. Support images, where used at all, calibrate a single scalar
-- the score threshold -- and never the prototype.

Two asymmetries are stated in the caption rather than buried: the method is
RGB-only (there is no honest way to caption a depth map for a model whose text
alignment came from photographs), and it necessarily runs in RADIO's SigLIP
adaptor space rather than the raw backbone space, because dot-producting a text
embedding against teacher-agnostic backbone features would be meaningless.

    python scripts/text_proto_table.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def latex_table(txt, ref, shots, seeds, captions, corr=None) -> str:
    res = txt["results"]["rgb"]
    have = [s for s in shots if str(s) in res]
    head = ["Prototype source", "Metric"] + [
        (r"\textbf{0}" + r"$^{\ddagger}$" if s == 0 else rf"\textbf{{{s}}}") for s in have]

    def row(label, metric, fmt="{:.3f}", best_high=True):
        cells = []
        for s in have:
            c = res[str(s)]
            v = c.get(metric)
            cells.append("--" if v is None else fmt.format(v))
        return [label, cells]

    rows = []
    blocks = [("F1", "f1", "{:.3f}"), ("recall", "recall", "{:.3f}"),
              ("precision", "precision", "{:.3f}"),
              ("count error", "count_mae", "{:.2f}")]
    for j, (lab, key, fmt) in enumerate(blocks):
        first = (r"\multirow{4}{*}{\shortstack[l]{Text captions\\(0-shot capable)}}"
                 if j == 0 else "")
        cells = []
        for s in have:
            v = res[str(s)][key]
            if key == "f1" and f"{key}_std" in res[str(s)]:
                cells.append(rf"{v:.3f} $\pm$ {res[str(s)]['f1_std']:.3f}")
            else:
                cells.append(fmt.format(v))
        rows.append([first, lab] + cells)
    rows.append(None)

    # same-space reference: labelled patches inside the SigLIP adaptor latent.
    # This is what isolates "caption vs labelled patches" from "which space".
    if corr is not None:
        sg = corr["f1_labelled_prototype"]["siglip"]
        cells = [r"n/a$^{\S}$" if (s == 0 or str(s) not in sg)
                 else rf"{sg[str(s)]['mean']:.3f} $\pm$ {sg[str(s)]['sd']:.3f}"
                 for s in have]
        rows.append([r"\shortstack[l]{Labelled patches\\(same SigLIP space)}",
                     "F1"] + cells)
        rows.append(None)

    # reference: the labelled-patch prototype on the same encoder, RGB
    ref_rgb = ref["summary"]["radio"]["rgb"]
    cells = []
    for s in have:
        if s == 0 or str(s) not in ref_rgb:
            cells.append(r"n/a$^{\S}$")
        else:
            c = ref_rgb[str(s)]
            cells.append(rf"{c['f1']:.3f} $\pm$ {c['f1_sd']:.3f}")
    rows.append([r"\multirow{2}{*}{\shortstack[l]{Labelled patches\\(backbone space)}}",
                 "F1"] + cells)
    cells = []
    for s in have:
        if s == 0 or str(s) not in ref_rgb:
            cells.append(r"n/a$^{\S}$")
        else:
            cells.append(f"{ref_rgb[str(s)]['count_mae']:.2f}")
    rows.append(["", "count error"] + cells)

    cap_list = "; ".join(f"``{c}''" for c in captions[:2])
    note = (rf"RGB only, {seeds} random support draws. The text prototype is built "
            r"from five sentences describing a pineapple crown from above and five "
            r"describing bare leaf canopy -- the actual confusion class -- embedded "
            r"with RADIO's SigLIP adaptor text tower and averaged. Examples: "
            rf"{cap_list}. "
            r"$^{\ddagger}$ genuinely zero-shot: the prototype never sees an image "
            r"and the threshold is fixed at the score's natural zero crossing "
            r"rather than fitted. In the other columns the support images "
            r"calibrate \emph{only} that one scalar; the prototype still never "
            r"sees them. "
            r"$^{\S}$ the labelled-patch prototype has no 0-shot form by "
            r"construction -- it needs at least one image to average. "
            r"The middle block runs labelled patches inside the \emph{same} "
            r"SigLIP-adaptor space as the captions, which isolates the prototype "
            r"source from the choice of feature space; the adaptor space is in "
            r"fact the better of the two for this task "
            r"(Table~\ref{tab:corr}), so the caption prototype's deficit cannot "
            r"be attributed to running in a weaker representation.")
    lines = [r"\begin{table*}[t]", r"  \centering", r"  \footnotesize",
             r"  \setlength{\tabcolsep}{2.5pt}",
             r"  \caption{Can a caption replace labelled examples? "
             r"Caption-derived versus labelled-patch prototypes on AM-RADIO.}",
             r"  \label{tab:text}",
             r"  \begin{tabular}{ll" + "c" * len(have) + "}",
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
    ap.add_argument("--text", type=Path,
                    default=Path("reports/fewshot_detection_radio_text.json"))
    ap.add_argument("--ref", type=Path,
                    default=Path("reports/fewshot_multiseed.json"))
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 2, 4, 10, 20, 40])
    ap.add_argument("--corr", type=Path,
                    default=Path("reports/feature_correspondence.json"),
                    help="adds the same-space labelled-patch control row")
    ap.add_argument("--tex", type=Path, default=Path("paper/table_text.tex"))
    args = ap.parse_args()

    txt = json.loads(args.text.read_text())
    ref = json.loads(args.ref.read_text())
    corr = (json.loads(args.corr.read_text()) if args.corr.exists() else None)
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text(
        f"% Auto-generated by scripts/text_proto_table.py -- {txt['seeds']} seeds.\n"
        "% Requires: \\usepackage{booktabs}, \\usepackage{multirow}\n\n"
        + latex_table(txt, ref, args.shots, txt["seeds"], txt["positive_captions"],
                      corr=corr))

    r = txt["results"]["rgb"]
    print(f"{'shots':>6} {'F1':>8} {'recall':>8} {'prec':>8} {'count err':>10}")
    for s in args.shots:
        if str(s) not in r:
            continue
        c = r[str(s)]
        print(f"{s:6d} {c['f1']:8.3f} {c['recall']:8.3f} {c['precision']:8.3f} "
              f"{c['count_mae']:10.2f}")
    ref_rgb = ref["summary"]["radio"]["rgb"]
    print(f"\nreference (labelled patches, RADIO backbone, RGB): "
          f"20-shot F1 {ref_rgb['20']['f1']:.3f}")
    print(f"wrote {args.tex}")


if __name__ == "__main__":
    main()
