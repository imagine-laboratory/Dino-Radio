"""Figures for the experiments section, straight from the per-seed CSV.

Every number is read from reports/per_seed_csv/all_per_seed.csv, so the
figures and the tables in the paper cannot disagree with the runs.
"""

from __future__ import annotations

import argparse
import csv
import collections
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical palette (dataviz reference instance, light mode).
BLUE, VIOLET, ORANGE, AQUA = "#2a78d6", "#4a3aa7", "#eb6834", "#1baf7a"
YELLOW, MAGENTA, GREEN = "#eda100", "#e87ba4", "#008300"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8b8a85"
GRID = "#e4e3df"

SHOTS = [1, 2, 4, 10, 20, 40]
# Decoder ablation (Figure 5): each stage of the instance decoder added in turn.
DECODER_STAGES = [("1. Otsu binarization, connected regions", "dinov2:ladder0_cc_rawbox"),
                  ("2. + disconnected regions merged", "dinov2:ladder1_merge"),
                  ("3. + size correction, centre offset", "dinov2:ladder2_box_correction"),
                  ("4. + geometry acceptance threshold", "dinov2:ladder3_quality_filter"),
                  ("5. + prominent score peak", "dinov2")]


def load(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def curve(rows, dataset, split, variant, modality, metric="f1", shots=SHOTS):
    mean, sd = [], []
    for shot in shots:
        values = [float(r[metric]) for r in rows
                  if r["dataset"] == dataset and r["query_split"] == split
                  and r["variant"] == variant and r["modality"] == modality
                  and int(r["shot"]) == shot and r[metric]]
        mean.append(np.mean(values) if values else np.nan)
        sd.append(np.std(values, ddof=1) if len(values) > 1 else 0.0)
    return np.array(mean), np.array(sd)


def style(ax, ylabel=None, xlabel=True):
    ax.set_xscale("log")
    ax.set_xticks(SHOTS)
    ax.set_xticklabels([str(s) for s in SHOTS], fontsize=7.4, color=INK2)
    ax.minorticks_off()
    ax.tick_params(axis="y", labelsize=7.4, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    if xlabel:
        ax.set_xlabel("support images $K$", fontsize=8, color=INK2, labelpad=2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=INK2, labelpad=3)


def band(ax, mean, sd, colour, label, marker="o", dashed=False, zorder=3):
    ax.fill_between(SHOTS, mean - sd, mean + sd, color=colour, alpha=0.10,
                    linewidth=0, zorder=zorder - 1)
    ax.plot(SHOTS, mean, color=colour, linewidth=1.8, marker=marker,
            markersize=3.4, markeredgecolor="white", markeredgewidth=0.7,
            linestyle=(0, (3.2, 1.6)) if dashed else "-",
            label=label, zorder=zorder, clip_on=False)


def figure_main(rows, out: Path) -> None:
    """Ours against both baselines, one panel per input condition."""
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), sharey=True)
    panels = [("rgb", "RGB"), ("depth", "Depth"), ("rgb+depth", "RGB + Depth")]
    # Ours in cool hues and solid; the two competitors warm/green and dashed,
    # so the reader separates method from backbone at a glance.
    series = (("geco2", AQUA, "GeCo2", "^", True),
              ("pet_dino", ORANGE, "PET-DINO", "s", True),
              ("radio", VIOLET, "Ours (AM-RADIO)", "D", False),
              ("dinov2", BLUE, "Ours (DINOv2-B)", "o", False))
    for ax, (modality, title) in zip(axes, panels):
        for order, (variant, colour, label, marker, dashed) in enumerate(series):
            mean, sd = curve(rows, "pineapple", "test", variant, modality)
            if np.isnan(mean).all():
                continue
            band(ax, mean, sd, colour, label, marker, dashed, zorder=3 + order)
        style(ax, ylabel="IoU F1" if modality == "rgb" else None)
        ax.set_title(title, fontsize=8.6, color=INK, pad=4)
        ax.set_ylim(0.0, 0.70)
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6])
    # The RGB+D panel has only our two curves, so its lower half is the one
    # place a legend does not sit on top of data.
    axes[2].annotate("both competitors\nare RGB-only", (44, 0.035), color=MUTED,
                     fontsize=6.8, ha="right", va="bottom", linespacing=1.25)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in ("Ours (DINOv2-B)", "Ours (AM-RADIO)",
                                       "PET-DINO", "GeCo2")]
    axes[2].legend([handles[i] for i in order], [labels[i] for i in order],
                   fontsize=6.6, frameon=False, loc="lower left", ncol=1,
                   handlelength=1.9, labelspacing=0.22, handletextpad=0.5,
                   borderpad=0.1, labelcolor=INK2)
    figure.tight_layout(pad=0.35, w_pad=0.9)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_main_compact(rows, out: Path, layout="quad") -> None:
    """The main comparison, re-laid out for one column.

    Two shapes.  "stack" puts the three input conditions in a vertical strip,
    sharing one x axis.  "quad" uses a 2x2 grid and spends the empty fourth
    cell on the legend, which is the smaller of the two on the page: three
    square-ish panels in two rows beat three in one column.
    """
    panels = [("rgb", "RGB"), ("depth", "Depth"), ("rgb+depth", "RGB + Depth")]
    series = (("geco2", AQUA, "GeCo2", "^", True),
              ("pet_dino", ORANGE, "PET-DINO", "s", True),
              ("radio", VIOLET, "Ours (AM-RADIO)", "D", False),
              ("dinov2", BLUE, "Ours (DINOv2-B)", "o", False))
    if layout == "stack":
        figure, axes = plt.subplots(3, 1, figsize=(3.35, 4.15), sharex=True,
                                    sharey=True)
        cells, legend_ax = list(axes), None
    else:
        figure, axes = plt.subplots(2, 2, figsize=(3.35, 2.95), sharex=True,
                                    sharey=True)
        cells, legend_ax = [axes[0][0], axes[0][1], axes[1][0]], axes[1][1]

    for index, (ax, (modality, title)) in enumerate(zip(cells, panels)):
        for order, (variant, colour, label, marker, dashed) in enumerate(series):
            mean, sd = curve(rows, "pineapple", "test", variant, modality)
            if np.isnan(mean).all():
                continue
            band(ax, mean, sd, colour, label, marker, dashed, zorder=3 + order)
        # In the quad layout the Depth panel sits above the legend, not above
        # another panel, so it needs its own x labels; sharex would drop them.
        bottom = (index == 2) if layout == "stack" else (index in (1, 2))
        left = True if layout == "stack" else (index in (0, 2))
        style(ax, ylabel="IoU F1" if left else None, xlabel=bottom)
        ax.set_title(title, fontsize=7.6, color=INK, pad=2.5)
        ax.set_ylim(0.0, 0.70)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax.tick_params(labelsize=6.8)
        if not left:
            ax.tick_params(labelleft=False)
        if bottom:
            ax.tick_params(labelbottom=True)

    handles, labels = cells[0].get_legend_handles_labels()
    order = [labels.index(l) for l in ("Ours (DINOv2-B)", "Ours (AM-RADIO)",
                                       "PET-DINO", "GeCo2")]
    hl = ([handles[i] for i in order], [labels[i] for i in order])
    if legend_ax is None:
        # nothing sits in the RGB+D panel's lower left, so the legend goes there
        cells[2].legend(*hl, fontsize=6.4, frameon=False, loc="lower left",
                        handlelength=1.8, labelspacing=0.2, handletextpad=0.45,
                        borderpad=0.1, labelcolor=INK2)
        cells[2].annotate("both competitors are RGB-only", (44, 0.30),
                          color=MUTED, fontsize=6.0, ha="right", va="bottom")
    else:
        legend_ax.axis("off")
        legend_ax.legend(*hl, fontsize=6.6, frameon=False, loc="center",
                         handlelength=1.9, labelspacing=0.5, handletextpad=0.5,
                         borderpad=0.1, labelcolor=INK2)
        legend_ax.annotate("both competitors\nare RGB-only", (0.5, 0.06),
                           xycoords="axes fraction", color=MUTED, fontsize=6.0,
                           ha="center", va="bottom", linespacing=1.25)
    figure.tight_layout(pad=0.3, w_pad=0.7, h_pad=0.6)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    w, h = figure.get_size_inches()
    print(f"  wrote {out}  ({w:.2f} x {h:.2f} in)")


def figure_combined(rows, out: Path) -> None:
    """Both metrics in one grid: rows are metrics, columns are input conditions.

    Quality and counting error for the same condition sit in one column, so the
    reader compares them without moving between figures.  The MAE row is
    logarithmic because the three methods span more than an order of magnitude.
    """
    figure, axes = plt.subplots(2, 3, figsize=(7.0, 3.9),
                                gridspec_kw=dict(height_ratios=[1, 1]))
    panels = [("rgb", "RGB"), ("depth", "Depth"), ("rgb+depth", "RGB + Depth")]
    series = (("geco2", AQUA, "GeCo2", "^", True),
              ("pet_dino", ORANGE, "PET-DINO", "s", True),
              ("radio", VIOLET, "Ours (AM-RADIO)", "D", False),
              ("dinov2", BLUE, "Ours (DINOv2-B)", "o", False))
    for column, (modality, title) in enumerate(panels):
        for row, metric in enumerate(("f1", "count_mae")):
            ax = axes[row][column]
            for order, (variant, colour, label, marker, dashed) in enumerate(series):
                mean, sd = curve(rows, "pineapple", "test", variant, modality,
                                 metric=metric)
                if np.isnan(mean).all():
                    continue
                ax.fill_between(SHOTS, np.maximum(mean - sd, 1e-2), mean + sd,
                                color=colour, alpha=0.10, linewidth=0,
                                zorder=2 + order)
                ax.plot(SHOTS, mean, color=colour, linewidth=1.7, marker=marker,
                        markersize=3.2, markeredgecolor="white",
                        markeredgewidth=0.65, label=label,
                        linestyle=(0, (3.2, 1.6)) if dashed else "-",
                        zorder=3 + order, clip_on=False)
            # The metric is named in the caption; the axis carries the unit
            # and its polarity only.
            label_y = {"f1": "IoU F1 $\\uparrow$",
                       "count_mae": "MAE $\\downarrow$"}[metric]
            style(ax, ylabel=label_y if column == 0 else None,
                  xlabel=(row == 1))
            if metric == "f1":
                ax.set_ylim(0.0, 0.70)
                ax.set_yticks([0.0, 0.2, 0.4, 0.6])
                ax.set_title(title, fontsize=8.6, color=INK, pad=4)
            else:
                ax.set_yscale("log")
                ax.set_yticks([1, 2, 5, 10, 30])
                ax.set_yticklabels(["1", "2", "5", "10", "30"])
                ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.set_ylim(0.9, 90)
            ax.tick_params(axis="y", which="both", labelsize=7.2, colors=INK2,
                           length=0)
            if column:
                ax.set_yticklabels([])
            if row == 0:
                ax.set_xticklabels([])   # the shared scale is labelled below
    axes[0][2].annotate("both competitors\nare RGB-only", (44, 0.055),
                        color=MUTED, fontsize=6.6, ha="right", va="bottom",
                        linespacing=1.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    order = [labels.index(l) for l in ("Ours (DINOv2-B)", "Ours (AM-RADIO)",
                                       "PET-DINO", "GeCo2")]
    axes[1][2].legend([handles[i] for i in order], [labels[i] for i in order],
                      fontsize=6.6, frameon=False, loc="upper center", ncol=2,
                      handlelength=1.7, labelspacing=0.22, handletextpad=0.5,
                      columnspacing=1.0, borderpad=0.1, labelcolor=INK2)
    figure.tight_layout(pad=0.35, w_pad=0.7, h_pad=0.6)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_count(rows, out: Path) -> None:
    """The same comparison on count MAE, stacked vertically for one column.

    MAE spans 1.1 to 70 across methods, so the y axis is logarithmic; a linear
    axis would compress every method except GeCo2 into one line.
    """
    figure, axes = plt.subplots(3, 1, figsize=(3.35, 4.9), sharex=True)
    panels = [("rgb", "RGB"), ("depth", "Depth"), ("rgb+depth", "RGB + Depth")]
    series = (("geco2", AQUA, "GeCo2", "^", True),
              ("pet_dino", ORANGE, "PET-DINO", "s", True),
              ("radio", VIOLET, "Ours (AM-RADIO)", "D", False),
              ("dinov2", BLUE, "Ours (DINOv2-B)", "o", False))
    for index, (ax, (modality, title)) in enumerate(zip(axes, panels)):
        for order, (variant, colour, label, marker, dashed) in enumerate(series):
            mean, sd = curve(rows, "pineapple", "test", variant, modality,
                             metric="count_mae")
            if np.isnan(mean).all():
                continue
            ax.fill_between(SHOTS, np.maximum(mean - sd, 1e-2), mean + sd,
                            color=colour, alpha=0.10, linewidth=0,
                            zorder=2 + order)
            ax.plot(SHOTS, mean, color=colour, linewidth=1.8, marker=marker,
                    markersize=3.4, markeredgecolor="white",
                    markeredgewidth=0.7, label=label,
                    linestyle=(0, (3.2, 1.6)) if dashed else "-",
                    zorder=3 + order, clip_on=False)
        # style() calls minorticks_off, so the log scale and its ticks are set
        # afterwards or the formatter is reset back to powers of ten.
        # The metric is named in the caption; the axis only needs the unit.
        style(ax, ylabel="MAE", xlabel=(index == len(panels) - 1))
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 30])
        ax.set_yticklabels(["1", "2", "5", "10", "30"])
        ax.tick_params(axis="y", which="both", labelsize=7.4, colors=INK2,
                       length=0)
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(0.9, 90)
        ax.set_title(title, fontsize=8.6, color=INK, pad=3)
    axes[0].annotate("lower is better", (1.05, 1.02), color=MUTED,
                     fontsize=6.8, ha="left", va="bottom")
    # Placed in the RGB+D panel's empty upper band, where only the legend sits.
    axes[2].annotate("both competitors are RGB-only", (44, 11), color=MUTED,
                     fontsize=6.8, ha="right", va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in ("Ours (DINOv2-B)", "Ours (AM-RADIO)",
                                       "PET-DINO", "GeCo2")]
    axes[2].legend([handles[i] for i in order], [labels[i] for i in order],
                   fontsize=6.6, frameon=False, loc="upper center", ncol=2,
                   handlelength=1.7, labelspacing=0.22, handletextpad=0.5,
                   columnspacing=1.0, borderpad=0.1, labelcolor=INK2)
    figure.tight_layout(pad=0.35, h_pad=0.7)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_mae_bars(rows, out: Path, shot=40) -> None:
    """One-column bar chart of count MAE for our two backbones only.

    Dropping the two competitors buys two things.  The axis can be linear and
    zero-based, because nothing sits an order of magnitude above the rest any
    more, so the RGB to RGB+D difference is read off the bar heights instead of
    being crushed by a log scale.  And the three input conditions fit side by
    side inside each backbone's group, which is where the comparison the figure
    is making actually lives.  The competitors' numbers go in the caption.
    """
    def shade(colour, amount):
        """Blend a palette colour toward white; 0 keeps it, 1 is white."""
        base = np.array(matplotlib.colors.to_rgb(colour))
        return tuple(base + (1.0 - base) * amount)

    figure, ax = plt.subplots(figsize=(3.35, 2.5))
    groups = (("dinov2", BLUE, "Ours (DINOv2-B)"),
              ("radio", VIOLET, "Ours (AM-RADIO)"))
    # Emphasis rises with the amount of input: RGB+D is the saturated bar.
    bars = (("rgb", "RGB", 0.48), ("depth", "Depth", 0.26),
            ("rgb+depth", "RGB+D", 0.0))
    width, gap = 0.30, 0.32
    positions, labels = [], []
    for group_index, (variant, colour, _title) in enumerate(groups):
        for bar_index, (modality, label, lighten) in enumerate(bars):
            mean, sd = curve(rows, "pineapple", "test", variant, modality,
                             metric="count_mae", shots=[shot])
            position = group_index * (len(bars) * width + gap) + bar_index * width
            ax.bar(position, mean[0], width * 0.80, yerr=sd[0],
                   color=shade(colour, lighten), linewidth=0, zorder=3,
                   error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=1.6))
            ax.annotate(f"{mean[0]:.2f}", (position, mean[0] + sd[0]),
                        ha="center", va="bottom", fontsize=6.0, color=INK2,
                        xytext=(0, 1.5), textcoords="offset points")
            positions.append(position)
            labels.append(label)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=6.5, color=INK2)
    ax.set_ylim(0, 2.02)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel("count MAE $\\downarrow$", fontsize=8, color=INK2, labelpad=3)
    ax.tick_params(axis="both", which="both", length=0, labelsize=7.4,
                   colors=INK2, pad=2)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    # Backbone names sit under their own group, so no legend is needed and the
    # bar colours are free to carry the input condition instead.
    for group_index, (variant, colour, title) in enumerate(groups):
        centre = (group_index * (len(bars) * width + gap)
                  + (len(bars) - 1) * width / 2)
        ax.annotate(title, (centre, 0), ha="center", va="top", fontsize=7.4,
                    color=colour, weight="bold", xytext=(0, -13),
                    textcoords="offset points", annotation_clip=False)
        rgb = curve(rows, "pineapple", "test", variant, "rgb",
                    metric="count_mae", shots=[shot])[0][0]
        both = curve(rows, "pineapple", "test", variant, "rgb+depth",
                     metric="count_mae", shots=[shot])[0][0]
        # The one number the figure exists to show, over the group it belongs to.
        ax.annotate(f"$-${100 * (1 - both / rgb):.0f}% vs. RGB",
                    (centre, 1.88), ha="center", va="center", fontsize=6.8,
                    color=colour, weight="bold")
    ax.set_xlim(-width * 0.8, positions[-1] + width * 0.8)
    figure.tight_layout(pad=0.3)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_mae_shots(rows, out: Path) -> None:
    """Count error for both backbones, every support size, as grouped bars.

    Bars are zero-based and the axis is linear, because a bar whose length is
    read on a log axis misstates the ratio it appears to show.  The panels are
    stacked so the figure holds a single column, and the spread is carried by
    the whiskers alone -- printing it again on every bar would double the
    number of labels for nothing.
    """
    def shade(colour, amount):
        base = np.array(matplotlib.colors.to_rgb(colour))
        return tuple(base + (1.0 - base) * amount)

    figure, axes = plt.subplots(2, 1, figsize=(3.35, 3.5), sharex=True,
                                sharey=True)
    panels = (("dinov2", BLUE, "DINOv2-B"), ("radio", VIOLET, "AM-RADIO"))
    series = (("rgb", "RGB", 0.52), ("depth", "Depth", 0.28),
              ("rgb+depth", "RGB+D", 0.0))
    width, gap = 0.28, 0.30
    span = len(series) * width + gap
    for ax, (variant, colour, title) in zip(axes, panels):
        for shot_index, shot in enumerate(SHOTS):
            for bar_index, (modality, _label, lighten) in enumerate(series):
                mean, sd = curve(rows, "pineapple", "test", variant, modality,
                                 metric="count_mae", shots=[shot])
                position = shot_index * span + bar_index * width
                ax.bar(position, mean[0], width * 0.84, yerr=sd[0],
                       color=shade(colour, lighten), linewidth=0, zorder=3,
                       error_kw=dict(ecolor=MUTED, elinewidth=0.6, capsize=1.1))
                ax.annotate(f"{mean[0]:.2f}", (position, mean[0] + sd[0]),
                            ha="center", va="bottom", fontsize=5.2, color=INK2,
                            rotation=90, xytext=(0, 1.8),
                            textcoords="offset points")
        ax.set_xticks([i * span + width for i in range(len(SHOTS))])
        ax.set_xticklabels([str(s) for s in SHOTS], fontsize=7.4, color=INK2)
        ax.set_xlim(-width * 0.9, (len(SHOTS) - 1) * span + 2 * width + width * 0.9)
        ax.set_ylim(0, 10.0)
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.tick_params(axis="both", which="both", length=0, labelsize=7.4,
                       colors=INK2, pad=2)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_ylabel("MAE $\\downarrow$", fontsize=8, color=INK2, labelpad=3)
        ax.set_title(title, fontsize=8.4, color=colour, pad=3, weight="bold")
    axes[1].set_xlabel("$K$", fontsize=8, color=INK2, labelpad=2)
    # The saturation ramp means the same thing in both panels, so the key is
    # drawn once in neutral grey rather than twice in two hues.
    handles = [plt.Rectangle((0, 0), 1, 1, color=shade("#3a3a3a", lighten),
                             label=label)
               for _m, label, lighten in series]
    figure.legend(handles=handles, fontsize=6.8, frameon=False, ncol=3,
                  loc="lower center", bbox_to_anchor=(0.5, 0.962),
                  handlelength=1.0, columnspacing=1.3, handletextpad=0.4,
                  labelcolor=INK2)
    figure.tight_layout(pad=0.3, h_pad=1.1, rect=(0, 0, 1, 0.955))
    figure.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_mae_gap(rows, out: Path) -> None:
    """Count MAE over every support size, one column.

    Each of our backbones appears twice, RGB dashed and RGB+D solid, with the
    area between them shaded: the shading is the benefit of adding depth, at
    every $K$ rather than at one.  Spread is drawn as capless whiskers rather
    than marker area -- the standard deviation ranges from 0.04 to 22, which no
    single size scale renders legibly.
    """
    figure, ax = plt.subplots(figsize=(3.35, 2.5))

    def whisker(x, mean, sd, colour, zorder):
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=colour, elinewidth=0.9,
                    capsize=0, alpha=0.55, zorder=zorder, clip_on=False)

    for variant, colour, label in (("dinov2", BLUE, "Ours (D2)"),
                                   ("radio", VIOLET, "Ours (RA)")):
        rgb, _rgb_sd = curve(rows, "pineapple", "test", variant, "rgb",
                             metric="count_mae")
        both, both_sd = curve(rows, "pineapple", "test", variant, "rgb+depth",
                              metric="count_mae")
        ax.fill_between(SHOTS, both, rgb, color=colour, alpha=0.18,
                        linewidth=0, zorder=2)
        ax.plot(SHOTS, rgb, color=colour, linewidth=1.2, zorder=3,
                linestyle=(0, (2.6, 1.6)), clip_on=False)
        whisker(SHOTS, both, both_sd, colour, 4)
        ax.plot(SHOTS, both, color=colour, linewidth=1.9, marker="o",
                markersize=3.2, markeredgecolor="white", markeredgewidth=0.6,
                zorder=5, clip_on=False, label=label)
    for variant, colour, label, marker in (("pet_dino", ORANGE, "PET-DINO", "s"),
                                           ("geco2", AQUA, "GeCo2", "^")):
        mean, sd = curve(rows, "pineapple", "test", variant, "rgb",
                         metric="count_mae")
        whisker(SHOTS, mean, sd, colour, 3)
        ax.plot(SHOTS, mean, color=colour, linewidth=1.4, marker=marker,
                markersize=3.0, markeredgecolor="white", markeredgewidth=0.6,
                linestyle=(0, (2.6, 1.6)), zorder=4, clip_on=False, label=label)

    style(ax, ylabel="MAE $\\downarrow$")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 30, 60])
    ax.set_yticklabels(["1", "2", "5", "10", "30", "60"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="y", which="both", labelsize=7.4, colors=INK2, length=0)
    ax.set_ylim(0.8, 320)
    ax.annotate("shading: RGB vs RGB+D gap\ndashed RGB, solid RGB+D",
                (40, 9.0), color=MUTED, fontsize=6.2, ha="right",
                va="center", linespacing=1.3)
    ax.legend(fontsize=6.2, frameon=False, loc="upper center", ncol=4,
              handlelength=1.5, columnspacing=0.7, handletextpad=0.35,
              borderpad=0.1, labelcolor=INK2)
    figure.tight_layout(pad=0.3)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_datasets(rows, out: Path) -> None:
    """The same comparison on two further benchmarks, at K=4 and K=20."""
    figure, axes = plt.subplots(1, 2, figsize=(3.35, 2.05))
    sets = [("amodal_apple", "test", "AmodalAppleSize"),
            ("phenobench", "val", "PhenoBench")]
    entries = (("dinov2", BLUE, "Ours (D2)"), ("radio", VIOLET, "Ours (RA)"),
               ("pet_dino", ORANGE, "PET-DINO"), ("geco2", AQUA, "GeCo2"))
    width = 0.20
    for ax, (dataset, split, title) in zip(axes, sets):
        positions = np.arange(2)
        for offset, (variant, colour, label) in enumerate(entries):
            shots = [4, 20]
            mean, sd = curve(rows, dataset, split, variant, "rgb", shots=shots)
            ax.bar(positions + (offset - 1.5) * width, mean, width * 0.86,
                   yerr=sd, color=colour, linewidth=0, zorder=3,
                   error_kw=dict(ecolor=MUTED, elinewidth=0.6, capsize=1.3))
        ax.set_xticks(positions)
        ax.set_xticklabels(["$K$=4", "$K$=20"], fontsize=7.4, color=INK2)
        ax.tick_params(axis="both", length=0, labelsize=7.4, colors=INK2)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_title(title, fontsize=8.2, color=INK, pad=4)
    for ax in axes:
        ax.set_ylabel("IoU F1", fontsize=8, color=INK2, labelpad=3)
        top = max(b.get_height() for b in ax.patches if np.isfinite(b.get_height()))
        ax.set_ylim(0, top * 1.28)
    # Four series leave no free corner in either panel, so the legend goes
    # underneath and is shared.
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _v, c, _l in entries]
    figure.legend(handles, [l for _v, _c, l in entries], fontsize=6.2,
                  frameon=False, loc="lower center", ncol=4, handlelength=0.9,
                  columnspacing=1.1, handletextpad=0.4, labelcolor=INK2,
                  bbox_to_anchor=(0.5, -0.02))
    figure.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.06, 1, 1))
    figure.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)
    print(f"  wrote {out}")


def figure_decoder_ablation(rows, out: Path) -> None:
    """Decoder ablation: one bar per stage, an IoU F1 segment then a MAE segment.

    DINOv2-B, RGB, pineapple test, averaged over K.  Each segment has its own
    scale (the metrics share no unit), so only segments of the same colour
    compare across rows; the bar's total length is not a quantity.  The scale
    maxima and the bar limit are fixed rather than fitted to the rows so the
    published figure is reproduced exactly; they leave room for every label.
    """
    scale, limit, share = {"f1": 0.521, "count_mae": 5.248}, 0.883, (0.5, 0.5)
    metrics = [("f1", "IoU F1 \u2191", "{:.3f}"), ("count_mae", "MAE \u2193", "{:.2f}")]
    # the paper's blue and orange, lightened so ink numbers read inside the bars
    colours = ("#86b6ef", "#f3a485")
    data = {label: {m: float(np.mean(curve(rows, "pineapple", "test", variant, "rgb", metric=m)[0]))
                    for m, _t, _f in metrics} for label, variant in DECODER_STAGES}
    width, left_edge, right_edge = 3.35, 0.565, 0.995
    figure, ax = plt.subplots(figsize=(width, 0.187 * len(DECODER_STAGES) + 0.2),
                              gridspec_kw={"left": left_edge, "right": right_edge})
    n = len(DECODER_STAGES)
    ax.set_xlim(0, limit)      # set first: label fitting measures data -> display units
    renderer = figure.canvas.get_renderer()
    pad = 0.012 * limit
    for i, (label, _variant) in enumerate(DECODER_STAGES):
        y, last, left = n - 1 - i, i == n - 1, 0.0
        for lane, ((metric, _title, fmt), colour) in enumerate(zip(metrics, colours)):
            value = data[label][metric]
            w = share[lane] * value / scale[metric]
            ax.barh(y, w, left=left, height=0.78, color=colour, edgecolor="white",
                    linewidth=0.8, zorder=2)
            text = ax.text(left + w - pad, y, fmt.format(value), va="center", ha="right",
                           fontsize=6.2, color=INK, zorder=3,
                           fontweight="bold" if last else "normal")
            # inside the segment unless the rendered number truly overflows it
            (x0, _), (x1, _), (p0, _) = ax.transData.transform(
                [(left, y), (left + w, y), (left + pad, y)])
            slack = (x1 - x0) - text.get_window_extent(renderer).width
            if slack < 1.0:
                text.set_x(left + w + pad)
                text.set_horizontalalignment("left")
            elif slack < 2 * (p0 - x0):
                text.set_x(left + w / 2)
                text.set_horizontalalignment("center")
            left += w
    x = 0.0
    for (_m, title, _f), colour in zip(metrics, colours):
        ax.scatter([x + 0.012 * limit], [n - 0.05], marker="s", s=12, color=colour,
                   clip_on=False, zorder=3)
        ax.text(x + 0.045 * limit, n - 0.05, title, va="center", ha="left", fontsize=7.0, color=INK)
        x += 0.4 * limit
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_yticks(range(n))
    ax.set_yticklabels([label for label, _v in DECODER_STAGES][::-1], fontsize=6.3, color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=3)
    for side in ax.spines.values():
        side.set_visible(False)
    figure.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print(f"  wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path("reports/per_seed_csv/all_per_seed.csv"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("reports/experiments_section_final"))
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.facecolor": "none", "figure.facecolor": "none",
        "savefig.facecolor": "none",
    })
    rows = load(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_main(rows, args.out_dir / "fig_pineapple_main.pdf")
    figure_main_compact(rows, args.out_dir / "fig_pineapple_main_quad.pdf", "quad")
    figure_main_compact(rows, args.out_dir / "fig_pineapple_main_stack.pdf", "stack")
    figure_count(rows, args.out_dir / "fig_pineapple_count_mae.pdf")
    figure_combined(rows, args.out_dir / "fig_pineapple_combined.pdf")
    figure_mae_bars(rows, args.out_dir / "fig_pineapple_mae_bars.pdf")
    figure_mae_shots(rows, args.out_dir / "fig_pineapple_mae_shots.pdf")
    figure_mae_gap(rows, args.out_dir / "fig_pineapple_mae_gap.pdf")
    figure_decoder_ablation(rows, args.out_dir / "fig_decoder_ablation.pdf")
    figure_datasets(rows, args.out_dir / "fig_other_datasets.pdf")
    for name in ("fig_pineapple_main", "fig_readout_spaces", "fig_other_datasets"):
        figure_main.__doc__  # keep linters quiet about unused imports
    print("  done")


if __name__ == "__main__":
    main()
