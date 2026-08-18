"""One figure: label efficiency of every encoder/space/modality worth comparing.

Eight series on shared axes -- mean F1 with +/-1 standard deviation over 30
random support draws, against the number of annotated support images:

    DINOv2-B            RGB, Depth, RGB+Depth
    AM-RADIO backbone   RGB, Depth, RGB+Depth
    AM-RADIO SigLIP     RGB+Depth   (its best modality)
    AM-RADIO CLIP       RGB         (its best modality)

Encoding follows the rest of the project: **colour is modality** (blue RGB,
orange Depth, green RGB+Depth) and **line style plus marker is the
encoder/readout space**, so a reader carrying intuition from the other figures
does not have to relearn anything.

Provenance note: the four AM-RADIO series all come from `spaces_shots.json` so
they share one numerical path. The same backbone numbers also exist in
`fewshot_multiseed.json` and agree to within 0.006 F1 -- the residual is
`pick_threshold` landing on a different quantile under float noise, not a
methodological difference. DINOv2 is only in `fewshot_multiseed.json`.

Points are dodged horizontally by a few percent so eight error bars at the same
support size stay readable; the dodge is cosmetic and does not move any x value.

    python scripts/overview_plot.py            # single-column, 3.4in
    python scripts/overview_plot.py --wide     # full-width, 7.0in
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

C_RGB, C_DEPTH, C_BOTH = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8880", "#e6e5e1"
SURFACE = "#fcfcfb"

# (source, key, modality, label, colour, linestyle, marker, filled)
SERIES = [
    ("ms", "dinov2", "rgb", "DINOv2 · RGB", C_RGB, "-", "o", True),
    ("ms", "dinov2", "depth", "DINOv2 · Depth", C_DEPTH, "-", "o", True),
    ("ms", "dinov2", "rgb+depth", "DINOv2 · RGB+D", C_BOTH, "-", "o", True),
    ("ss", "backbone", "rgb", "RADIO bb · RGB", C_RGB, "--", "s", False),
    ("ss", "backbone", "depth", "RADIO bb · Depth", C_DEPTH, "--", "s", False),
    ("ss", "backbone", "rgb+depth", "RADIO bb · RGB+D", C_BOTH, "--", "s", False),
    ("ss", "siglip", "rgb+depth", "RADIO SigLIP · RGB+D", C_BOTH, ":", "^", True),
    ("ss", "clip", "rgb", "RADIO CLIP · RGB", C_RGB, ":", "D", True),
]


def load(ms_path: Path, ss_path: Path, shots):
    ms = json.loads(ms_path.read_text())
    ss = json.loads(ss_path.read_text())
    out = []
    for src, key, mode, label, col, ls, mk, filled in SERIES:
        mean, sd = [], []
        for s in shots:
            if src == "ms":
                c = ms["summary"][key][mode][str(s)]
                mean.append(c["f1"]); sd.append(c["f1_sd"])
            else:
                v = np.array(ss["results"][key][mode][str(s)])
                mean.append(float(v.mean())); sd.append(float(v.std(ddof=1)))
        out.append((label, col, ls, mk, filled, np.array(mean), np.array(sd)))
    return out, ms["seeds"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ms", type=Path, default=Path("reports/fewshot_multiseed.json"))
    ap.add_argument("--ss", type=Path, default=Path("reports/spaces_shots.json"))
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20, 40])
    ap.add_argument("--out", type=Path, default=Path("paper/figures/overview.pdf"))
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--fs", type=float, default=8.0, help="base font size in points")
    ap.add_argument("--no-std", action="store_true",
                    help="drop the error bars and tighten the y-axis to the means; "
                         "the spread is still reported in tab:spaces-*")
    args = ap.parse_args()

    series, seeds = load(args.ms, args.ss, args.shots)
    fs = args.fs
    plt.rcParams.update({
        "font.size": fs, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.5,
    })

    # Design at final print width so \includegraphics[width=\linewidth] scales
    # by 1.0 and the point sizes above are exactly what appears on the page.
    w = 7.0 if args.wide else 3.4
    h = 3.5 if args.wide else 4.3
    fig, ax = plt.subplots(figsize=(w, h))

    x = np.array(args.shots, float)
    n = len(series)
    for i, (label, col, ls, mk, filled, mean, sd) in enumerate(series):
        # Multiplicative dodge (the axis is log, so a constant factor keeps the
        # offset even across decades). Only needed to stop eight error bars
        # colliding -- with no bars it would just draw points off their true x.
        dodge = 0.0 if args.no_std else 0.021
        xd = x * (1.0 + (i - (n - 1) / 2) * dodge)
        # The 1-shot standard deviation is ~0.2, so at full opacity eight sets
        # of whiskers bury the means they belong to. Fading only the bars keeps
        # the spread visible without letting it dominate the plateau.
        ax.errorbar(xd, mean, yerr=None if args.no_std else sd,
                    color=col, linestyle=ls, marker=mk,
                    markersize=3.6, linewidth=1.2, elinewidth=0.7, capsize=1.5,
                    ecolor=to_rgba(col, 0.40),
                    markerfacecolor=col if filled else SURFACE,
                    markeredgecolor=col, markeredgewidth=0.9,
                    label=label, zorder=3 - 0.1 * i)

    ax.set_xscale("log")
    ax.set_xticks(args.shots)
    ax.set_xticklabels([str(s) for s in args.shots])
    ax.minorticks_off()
    ax.set_xlabel("annotated support images", color=INK2, fontsize=fs + 1)
    ax.set_ylabel("F1", color=INK2, fontsize=fs + 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.grid(axis="y", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(x[0] * 0.88, x[-1] * 1.14)
    if args.no_std:
        # Without whiskers the axis no longer has to cover mean-2sd; fitting it
        # to the means alone roughly triples the vertical separation between
        # curves, which is the whole point of dropping them.
        lo = min(m.min() for *_, m, _ in series)
        hi = max(m.max() for *_, m, _ in series)
        pad = 0.06 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(MultipleLocator(0.02))

    ncol = 2 if not args.wide else 3
    ax.legend(frameon=False, fontsize=fs - 1.2, labelcolor=INK2, ncol=ncol,
              loc="upper center", bbox_to_anchor=(0.5, -0.13),
              handlelength=2.4, columnspacing=1.0, handletextpad=0.5)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}  ({w}x{h} in, base font {fs}pt, {seeds} seeds, "
          f"{len(series)} series)")


if __name__ == "__main__":
    main()
