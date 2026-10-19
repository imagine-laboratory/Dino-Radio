"""LaTeX tables for the experiments section, generated from the per-seed CSV."""

from __future__ import annotations

import argparse, csv, json
from pathlib import Path
import numpy as np

SHOTS = [1, 2, 4, 10, 20, 40]
MODE = {"rgb": "RGB", "depth": "Depth", "rgb+depth": "RGB+D"}


def load(path): return list(csv.DictReader(path.open()))


def cell(rows, dataset, variant, modality, shot, metric="f1", split="test",
         depth_source=None):
    v = [float(r[metric]) for r in rows if r["dataset"] == dataset
         and r["query_split"] == split and r["variant"] == variant
         and r["modality"] == modality and int(r["shot"]) == shot
         and (depth_source is None or modality == "rgb"
              or r["depth_source"] == depth_source)
         and r[metric]]
    if not v:
        return None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def fmt(value, best=False):
    if value is None:
        return "--"
    mean, sd = value
    body = f"\\textbf{{{mean:.3f}}}" if best else f"{mean:.3f}"
    return f"{body}\\,\\tiny{{$\\pm${sd:.3f}}}"


def main_table(rows, out: Path, metric="f1", label="iou") -> None:
    blocks = [
        ("Ours (DINOv2-B)", "dinov2", ("rgb", "depth", "rgb+depth")),
        ("Ours (AM-RADIO)", "radio", ("rgb", "depth", "rgb+depth")),
        ("PET-DINO~\\cite{PLACEHOLDER}", "pet_dino", ("rgb", "depth")),
        ("GeCo2~\\cite{PLACEHOLDER}", "geco2", ("rgb", "depth")),
    ]
    body, records = [], []
    for name, variant, modalities in blocks:
        for modality in modalities:
            records.append((name, variant, modality,
                            [cell(rows, "pineapple", variant, modality, s, metric)
                             for s in SHOTS]))
    # Best per (modality, shot) so the bold marks a like-for-like winner.
    best = {}
    for modality in MODE:
        for i, _ in enumerate(SHOTS):
            values = [r[3][i][0] for r in records if r[2] == modality and r[3][i]]
            if values:
                best[(modality, i)] = max(values)
    previous = None
    for name, variant, modality, cells in records:
        if previous is not None and name != previous:
            body.append("    \\midrule")
        previous = name
        rendered = [fmt(c, c is not None and
                        abs(c[0] - best.get((modality, i), -1)) < 1e-12)
                    for i, c in enumerate(cells)]
        body.append(f"    {name} & {MODE[modality]} & " + " & ".join(rendered) + " \\\\")
    header = " & ".join(f"\\textbf{{{s}}}" for s in SHOTS)
    metric_name = {"f1": "IoU F1", "point_f1": "point-centre F1",
                   "count_mae": "count MAE"}[metric]
    text = "\n".join([
        "\\begin{table*}[t]", "  \\centering", "  \\footnotesize",
        "  \\setlength{\\tabcolsep}{4pt}",
        f"  \\caption{{\\textbf{{Pineapple test split, {metric_name}.}} Mean\\,$\\pm$\\,standard "
        "deviation over five paired support draws; all methods see the identical "
        "episodes. Depth is predicted by Depth Anything~v2; the two competitors are "
        "native RGB models, so their depth rows feed the predicted depth map as a "
        "three-channel image. \\textbf{Bold} marks the best cell per input condition "
        "and support size.}",
        f"  \\label{{tab:pineapple-{label}}}",
        "  \\begin{tabular}{ll" + "c" * len(SHOTS) + "}", "    \\toprule",
        f"    Method & Input & {header} \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table*}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


def main_table_vertical(rows, out: Path, shots=(1, 2, 4, 10, 20, 40)) -> None:
    """Transposed main table: support size down the side, methods across.

    Sized for a single column, which forces two economies: the spread is
    dropped (Figure~1 shows it as bands) and the leading zero goes with it.
    """
    groups = [("rgb", "RGB", ("dinov2", "radio", "pet_dino", "geco2")),
              ("depth", "Depth", ("dinov2", "radio", "pet_dino", "geco2")),
              ("rgb+depth", "RGB\\,+\\,D", ("dinov2", "radio"))]
    # Two-letter codes: spelling the methods out costs ~18pt more than a
    # single column has, and the caption carries the legend.
    head = {"dinov2": "\\textbf{D2}", "radio": "\\textbf{RA}",
            "pet_dino": "PET", "geco2": "GeCo"}
    trim = lambda v: f"{v:.3f}"[1:] if f"{v:.3f}".startswith("0.") else f"{v:.3f}"

    def stacked(mean_text, sd):
        """Mean over its spread, so the pair costs height instead of width."""
        return ("\\shortstack{" + mean_text
                + "\\\\[-1pt]{\\tiny$\\pm$" + trim(sd) + "}}")

    flat = [(modality, variant) for modality, _t, variants in groups
            for variant in variants]
    table = {}
    for shot in shots:
        for modality, variant in flat:
            table[(shot, modality, variant)] = cell(
                rows, "pineapple", variant, modality, shot, "f1")
    # Best per (modality, shot), so bold compares like with like.
    best = {}
    for shot in shots:
        for modality, _t, variants in groups:
            values = [table[(shot, modality, v)][0] for v in variants
                      if table[(shot, modality, v)]]
            if values:
                best[(shot, modality)] = max(values)

    body = []
    for shot in shots:
        cells = []
        for modality, variant in flat:
            value = table[(shot, modality, variant)]
            if value is None:
                cells.append("--")
                continue
            won = abs(value[0] - best[(shot, modality)]) < 1e-12
            head_text = (f"\\textbf{{{trim(value[0])}}}" if won
                         else trim(value[0]))
            cells.append(stacked(head_text, value[1]))
        body.append(f"    {shot} & " + " & ".join(cells) + " \\\\")

    spans, rules, heads, start = [], [], [], 2
    for _m, title, variants in groups:
        spans.append(f"\\multicolumn{{{len(variants)}}}{{c}}{{{title}}}")
        rules.append(f"\\cmidrule(lr){{{start}-{start + len(variants) - 1}}}")
        heads += [head[v] for v in variants]
        start += len(variants)
    text = "\n".join([
        "\\begin{table}[t]", "  \\centering", "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{2.4pt}",
        "  \\caption{\\textbf{Pineapple test split, IoU F1.} Mean over five paired "
        "support draws, with the standard deviation set beneath each mean. "
        "All methods see the identical episodes. \\textbf{D2} and "
        "\\textbf{RA} are \\emph{our} detector on DINOv2-B and AM-RADIO; PET and "
        "GeCo are PET-DINO~\\cite{PLACEHOLDER} and GeCo2~\\cite{PLACEHOLDER}, "
        "native RGB models with no RGB\\,+\\,D path. Depth is predicted by Depth "
        "Anything~v2. \\textbf{Bold} marks the best method per input condition and "
        "support size.}",
        "  \\label{tab:pineapple-iou}",
        "  \\begin{tabular}{l" + "c" * len(flat) + "}", "    \\toprule",
        "    & " + " & ".join(spans) + " \\\\",
        "    " + "".join(rules),
        "    $K$ & " + " & ".join(heads) + " \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


def cross_table(rows, out: Path) -> None:
    """Ours against both baselines on all three benchmarks, all three inputs.

    Sized for a single column: the dataset name and its aerial mark ride in a
    spanning sub-header instead of two dedicated columns, which is what makes
    six numeric columns fit.
    """
    # Aerial = nadir view from a UAV.  AmodalAppleSize is captured from the
    # ground inside the orchard canopy, which is why it behaves differently.
    sets = [("pineapple", "test", "Pineapple", True),
            ("amodal_apple", "test", "AmodalAppleSize", False),
            ("phenobench", "val", "PhenoBench", True)]
    shots = [4, 20]
    columns = [(m, s) for m in ("rgb", "depth", "rgb+depth") for s in shots]
    trim = lambda v: f"{v:.3f}"[1:] if f"{v:.3f}".startswith("0.") else f"{v:.3f}"

    def stacked(mean_text, sd):
        """Spread set beneath the mean, so it costs height rather than width."""
        return ("\\shortstack{" + mean_text
                + "\\\\[-1pt]{\\tiny$\\pm$" + trim(sd) + "}}")

    body = []
    for position, (dataset, split, title, aerial) in enumerate(sets):
        # The CSV contains both the noisy sensor-depth run and its DA3
        # replacement for AmodalApple. Select one source so each statistic is
        # computed from five seeds, rather than pooling two different runs.
        depth_sources = {
            "pineapple": {m: "depth_anything_v2" for m in MODE},
            "amodal_apple": {
                "rgb": "sensor",
                "depth": "depth_anything_3",
                "rgb+depth": "depth_anything_3",
            },
            "phenobench": {m: "depth_anything_3" for m in MODE},
        }
        block = []
        for name, variant in (("Ours (D2)", "dinov2"), ("Ours (RA)", "radio"),
                              ("PET-DINO", "pet_dino"), ("GeCo2", "geco2")):
            block.append((name, [cell(rows, dataset, variant, modality, shot,
                                      "f1", split,
                                      depth_sources[dataset][modality])
                                 for modality, shot in columns]))
        best = []
        for index in range(len(columns)):
            values = [cells[index][0] for _n, cells in block if cells[index]]
            best.append(max(values) if values else None)
        if position:
            body.append("    \\midrule")
        mark = "\\checkmark\\,aerial" if aerial else "$\\times$\\,ground-level"
        body.append(f"    \\multicolumn{{{1 + len(columns)}}}{{l}}"
                    f"{{\\textit{{{title}}} \\hfill \\scriptsize {mark}}} \\\\")
        for name, cells in block:
            rendered = []
            for index, value in enumerate(cells):
                if value is None:
                    # A dash marks a condition the competitor cannot compute:
                    # both are native RGB models with no RGB+D path.
                    rendered.append("--")
                    continue
                won = best[index] is not None and abs(value[0] - best[index]) < 1e-12
                head_text = (f"\\textbf{{{trim(value[0])}}}" if won
                             else trim(value[0]))
                rendered.append(stacked(head_text, value[1]))
            body.append(f"    \\quad {name} & " + " & ".join(rendered) + " \\\\")

    text = "\n".join([
        "\\begin{table}[t]", "  \\centering", "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{3pt}",
        "  \\caption{\\textbf{The same protocol on three benchmarks.} IoU F1, "
        "mean over five paired support draws with the standard deviation set "
        "beneath each mean. \\emph{Ours (D2)} and \\emph{Ours (RA)} "
        "are our detector on DINOv2-B and AM-RADIO. PhenoBench withholds its test "
        "annotations, so its query split is the official validation set. Dashes "
        "mark conditions the competitors cannot compute: both are native RGB "
        "models with no RGB\\,+\\,D path. \\textbf{Bold} marks the best method "
        "within each dataset and column.}",
        "  \\label{tab:other-datasets}",
        "  \\begin{tabular}{l" + "c" * len(columns) + "}", "    \\toprule",
        "    & \\multicolumn{2}{c}{RGB} & \\multicolumn{2}{c}{Depth}"
        " & \\multicolumn{2}{c}{RGB\\,+\\,D} \\\\",
        "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "    Method & $K$4 & $K$20 & $K$4 & $K$20 & $K$4 & $K$20 \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


ABLATION = [
    ("(a)", "cosine", "$C{=}2$", "dinov2:proto_cosine_c2"),
    ("(b)", "cosine", "fitted", "dinov2:proto_cosine_fitted"),
    ("(c)", "whitened", "$C{=}2$", "dinov2:proto_whitened_c2"),
    ("(d)", "whitened", "fitted", "dinov2"),
    ("(e)", "whitened$^{\\alpha}$", "fitted", "dinov2:proto_alpha015"),
]


def ablation_table(rows, out: Path, shots=(1, 4, 20, 40), modality="rgb") -> None:
    """Component ablation: each contribution added on top of the prior pipeline."""
    values = {tag: [cell(rows, "pineapple", variant, modality, s)[0] for s in shots]
              for tag, _proto, _otsu, variant in ABLATION}
    best = [max(values[t][i] for t in values) for i in range(len(shots))]
    body = []
    for tag, proto, otsu, _path in ABLATION:
        cells = []
        for index, value in enumerate(values[tag]):
            won = abs(value - best[index]) < 1e-12
            cells.append(f"\\textbf{{{value:.3f}}}" if won else f"{value:.3f}")
        full = " \\rowcolor{black!5}" if tag == "(d)" else ""
        body.append(f"    {tag} & {proto} & {otsu} & " + " & ".join(cells) + " \\\\")
    text = "\n".join([
        "\\begin{table}[t]", "  \\centering", "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{4pt}",
        "  \\caption{\\textbf{Component ablation}, DINOv2-B, RGB, pineapple test, "
        "IoU F1 over the same five paired draws. Row~(a) is the pipeline without "
        "either contribution; (d) is the full method. Row~(e) replaces the "
        "token-to-dimension shrinkage with a fixed $\\alpha{=}0.15$. "
        "\\textbf{Bold} marks the best cell per support size.}",
        "  \\label{tab:ablation}",
        "  \\begin{tabular}{lll" + "c" * len(shots) + "}", "    \\toprule",
        "    & Prototype & Otsu & "
        + " & ".join(f"\\textbf{{{s}}}" for s in shots) + " \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


def shuffle_table(rows, out: Path, encoders=("dinov2", "radio"),
                  shots=(1, 4, 20, 40), all_shots=(1, 2, 4, 10, 20, 40)) -> None:
    """Aligned versus cross-block shuffled depth, on both metrics.

    The two metrics disagree, which is the reason both are shown.  Detection
    quality is nearly indifferent to shuffling once the support set is large --
    on DINOv2-B the shuffled field even scores higher at two support sizes --
    while counting error is worse under shuffling at every support size for
    both backbones.  Reporting F1 alone would understate the effect and invite
    the reading that depth alignment does not matter.

    $\\Delta$ is signed so that positive always means aligned is better: it is
    aligned $-$ shuffled for F1, and shuffled $-$ aligned for MAE.
    """
    label = {"dinov2": "DINOv2-B", "radio": "AM-RADIO"}

    def pair(encoder, shot, metric):
        return (cell(rows, "pineapple", encoder, "rgb+depth", shot, metric)[0],
                cell(rows, "pineapple", f"{encoder}:shuffled_depth", "rgb+depth", shot, metric)[0])

    blocks = [("f1", "IoU F1 $\\uparrow$", "{:.3f}", "${:+.3f}$", 1),
              ("count_mae", "count MAE $\\downarrow$", "{:.2f}", "${:+.2f}$", -1)]
    body = []
    for block_index, (metric, title, fmt, dfmt, sign) in enumerate(blocks):
        if block_index:
            body.append("    \\midrule")
        body.append(f"    \\multicolumn{{{2 + len(shots) + 2}}}{{l}}"
                    f"{{\\emph{{{title}}}}} \\\\[1pt]")
        for encoder_index, encoder in enumerate(encoders):
            if encoder_index:
                body.append("    \\addlinespace[1pt]")
            aligned = [pair(encoder, s, metric)[0] for s in shots]
            shuffled = [pair(encoder, s, metric)[1] for s in shots]
            # Signed so positive is always "aligned wins", whichever the metric.
            delta = [sign * (a - b) for a, b in zip(aligned, shuffled)]
            every = [sign * (lambda p: p[0] - p[1])(pair(encoder, s, metric))
                     for s in all_shots]
            mean_delta = float(np.mean(every))
            wins = sum(1 for d in every if d > 0)
            body += [
                f"    {label[encoder]} & aligned & "
                + " & ".join(fmt.format(v) for v in aligned) + " & & \\\\",
                "     & shuffled & "
                + " & ".join(fmt.format(v) for v in shuffled) + " & & \\\\",
                "     & $\\Delta$ & "
                + " & ".join(dfmt.format(v) for v in delta)
                + " & $\\mathbf{" + dfmt.format(mean_delta).strip("$") + "}$"
                + f" & {wins}/{len(all_shots)} \\\\",
            ]
    text = "\n".join([
        "\\begin{table}[t]", "  \\centering", "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{2pt}",
        "  \\caption{\\textbf{Shuffled-depth control}, RGB\\,+\\,D, pineapple test. "
        "Each query keeps its RGB features but takes depth from another capture "
        "block, destroying only spatial correspondence. $\\Delta$ is signed so "
        "positive favours aligned depth (aligned $-$ shuffled for F1, shuffled "
        "$-$ aligned for MAE). \\emph{mean} and \\emph{wins} span all six support "
        "sizes, including $K{=}2$ and $10$, not shown.}",
        "  \\label{tab:shuffle}",
        "  \\begin{tabular}{ll" + "c" * len(shots) + "cc}", "    \\toprule",
        "    Encoder & Depth & "
        + " & ".join(f"\\textbf{{{s}}}" for s in shots)
        + " & \\textbf{mean} & \\textbf{wins} \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


def budget_table(baselines, out: Path, shots=(1, 2, 4, 10, 20, 40)) -> None:
    """Annotation budget: boxes in the K support images, from the episode records.

    Every method receives the same boxes, so any baseline's records carry the
    count; GeCo2's are used because it ran on all three datasets at every K.
    """
    sets = [("pineapple", "test", "Pineapple Plantation"),
            ("amodal_apple", "test", "AmodalAppleSize"),
            ("phenobench", "val", "PhenoBench")]
    body = []
    for dataset, split, title in sets:
        cells = []
        for shot in shots:
            v = [float(r["n_exemplars"]) for r in baselines
                 if r["method"] == "geco2" and r["dataset"] == dataset
                 and r["query_split"] == split and r["modality"] == "rgb"
                 and int(r["shot"]) == shot and r["n_exemplars"]]
            cells.append(f"{np.mean(v):.0f}" if v else "--")
        body.append(f"    {title:<20s} & " + " & ".join(cells) + " \\\\")
    text = "\n".join([
        "\\begin{table}[t]", "  \\centering", "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{4pt}",
        "  \\caption{\\textbf{Annotation budget per support size.} Annotated boxes "
        "contained in the $K$ support images, i.e.\\ the boxes every method receives, "
        "as the mean over the five paired support draws. Counts refer to the "
        "$544{\\times}544$ support crops used by all methods. PhenoBench is evaluated "
        "up to $K{=}20$: support images come from distinct capture blocks, and its "
        "training split has only 21.}",
        "  \\label{tab:budget}",
        "  \\begin{tabular}{l*{6}{c}}", "    \\toprule",
        "    Dataset & " + " & ".join(f"\\textbf{{{s}}}" for s in shots) + " \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


def encoder_table(rows, out: Path, shots=(1, 4, 20, 40), datasets=("pineapple",)) -> None:
    """The same pipeline with DINOv2-B or an ImageNet ResNet-50, RGB, IoU F1.

    The paper prints the pineapple block; pass all three dataset names for the
    full comparison (the other two do not change the argument).
    """
    sets = [s for s in (("pineapple", "test", "Pineapple (aerial)"),
                        ("amodal_apple", "test", "AmodalAppleSize (ground-level)"),
                        ("phenobench", "val", "PhenoBench (aerial)")) if s[0] in datasets]
    names = {"pet_dino": "PET-DINO", "geco2": "GeCo2"}
    body = []
    for index, (dataset, split, title) in enumerate(sets):
        mean = lambda variant, s: (cell(rows, dataset, variant, "rgb", s, split=split) or (None,))[0]
        # the strongest baseline on this dataset, by mean RGB IoU F1 over K
        strongest = max(names, key=lambda b: np.nanmean(
            [mean(b, s) if mean(b, s) is not None else np.nan for s in SHOTS]))
        block = [("Ours, DINOv2-B", "dinov2"), ("Ours, ResNet-50", "resnet50"),
                 (f"{names[strongest]} (strongest baseline)", strongest)]
        if index:
            body.append("    \\midrule")
        body.append(f"    \\multicolumn{{{1 + len(shots)}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        values = {variant: [mean(variant, s) for s in shots] for _label, variant in block}
        for label, variant in block:
            cells = []
            for i, v in enumerate(values[variant]):
                column = [values[b][i] for _l, b in block if values[b][i] is not None]
                if v is None:
                    cells.append("--")
                elif abs(v - max(column)) < 1e-12:
                    cells.append(f"\\textbf{{{v:.3f}}}")
                else:
                    cells.append(f"{v:.3f}")
            body.append(f"    \\quad {label} & " + " & ".join(cells) + " \\\\")
    text = "\n".join([
        "\\begin{table}[t]", "  \\centering", "  \\scriptsize",
        "  \\setlength{\\tabcolsep}{4pt}",
        "  \\caption{\\textbf{Frozen-encoder ablation}, RGB, IoU F1, mean over the five "
        "paired support draws. The proposed pipeline is run unchanged with DINOv2-B and "
        "with an ImageNet-supervised ResNet-50 (layer-3 features, also a $32{\\times}32$ "
        "grid); the strongest baseline on each dataset is shown for reference. "
        "\\textbf{Bold} marks the best cell per dataset and support size.}",
        "  \\label{tab:encoder}",
        "  \\begin{tabular}{@{}l*{" + str(len(shots)) + "}{c}@{}}", "    \\toprule",
        "    Method & " + " & ".join(f"\\textbf{{{s}}}" for s in shots) + " \\\\",
        "    \\midrule", *body, "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])
    out.write_text(text)
    print(f"  wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path("reports/per_seed_csv/all_per_seed.csv"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("reports/experiments_section_final"))
    args = parser.parse_args()
    rows = load(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    main_table(rows, args.out_dir / "table_pineapple_iou.tex", "f1", "iou")
    main_table_vertical(rows, args.out_dir / "table_pineapple_iou_vertical.tex")
    main_table(rows, args.out_dir / "table_pineapple_point.tex", "point_f1", "point")
    cross_table(rows, args.out_dir / "table_other_datasets.tex")
    ablation_table(rows, args.out_dir / "table_ablation.tex")
    shuffle_table(rows, args.out_dir / "table_shuffle_control.tex")
    budget_table(load(args.csv.parent / "baselines_per_seed.csv"), args.out_dir / "table_budget.tex")
    encoder_table(rows, args.out_dir / "table_encoder.tex")


if __name__ == "__main__":
    main()
