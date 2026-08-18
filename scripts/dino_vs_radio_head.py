"""One figure: real DINOv2-B against AM-RADIO's *imitation* of DINOv2.

RADIO's `dino_v2` adaptor is a ~12M-parameter MLP trained during distillation to
reproduce what DINOv2 would have produced for the same patch. So this compares
the teacher against the student's impression of it, on identical support draws.

Colour is modality (the project convention); solid is the real encoder, dashed
is RADIO's head. Read the comparison as the vertical distance between the two
lines of the same colour.

Nothing on this figure encodes uncertainty. Error bars are omitted because the
1-shot standard deviation is ~0.2 and swamps every gap shown; spread is reported
in tab:f1 and tab:spaces-*.

    python scripts/dino_vs_radio_head.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

C_RGB, C_DEPTH, C_BOTH = "#2a78d6", "#eb6834", "#1baf7a"
INK2, GRID, SURFACE = "#52514e", "#e6e5e1", "#fcfcfb"
MODES = [("rgb", "RGB", C_RGB), ("depth", "Depth", C_DEPTH),
         ("rgb+depth", "RGB+Depth", C_BOTH)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ms", type=Path, default=Path("reports/fewshot_multiseed.json"))
    ap.add_argument("--ss", type=Path, default=Path("reports/spaces_shots.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("paper/figures/dino_vs_radiohead.pdf"))
    ap.add_argument("--fs", type=float, default=8.0)
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--gap", action="store_true",
                    help="shade the area between each matched pair (off by "
                         "default: it is easily misread as a confidence band)")
    args = ap.parse_args()

    ms = json.loads(args.ms.read_text())
    ss = json.loads(args.ss.read_text())
    shots = ms["shots"]
    x = np.array(shots, float)
    fs = args.fs

    plt.rcParams.update({
        "font.size": fs, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.5,
    })
    w, h = (6.8, 3.2) if args.wide else (3.4, 3.0)
    fig, ax = plt.subplots(figsize=(w, h))

    lo, hi = 1.0, 0.0
    for key, label, col in MODES:
        real = np.array([ms["summary"]["dinov2"][key][str(s)]["f1"] for s in shots])
        head = np.array([np.mean(ss["results"]["dino_v2"][key][str(s)]) for s in shots])
        # A shaded band between the pair reads as a confidence interval to most
        # readers, which it is not -- so it is off by default. --gap re-enables.
        if args.gap:
            ax.fill_between(x, real, head, color=col, alpha=0.13, lw=0)
        ax.plot(x, real, "-", color=col, marker="o", ms=3.4, lw=1.4)
        ax.plot(x, head, "--", color=col, marker="s", ms=3.4, lw=1.4,
                markerfacecolor=SURFACE, markeredgecolor=col, markeredgewidth=0.9)
        lo, hi = min(lo, real.min(), head.min()), max(hi, real.max(), head.max())

    ax.set_xscale("log")
    ax.set_xticks(shots)
    ax.set_xticklabels([str(s) for s in shots])
    ax.minorticks_off()
    ax.set_xlim(x[0] * 0.9, x[-1] * 1.08)
    pad = 0.05 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.set_xlabel("annotated support images", color=INK2, fontsize=fs + 1)
    ax.set_ylabel("F1", color=INK2, fontsize=fs + 1)
    ax.grid(axis="y", lw=0.5)
    ax.set_axisbelow(True)

    # two small legends: one for what the colour means, one for what the style
    # means -- cheaper than six combined entries
    mod = [Line2D([], [], color=c, lw=2.4, label=l) for _, l, c in MODES]
    sty = [Line2D([], [], color="#666", ls="-", marker="o", ms=3.4, lw=1.4,
                  label="DINOv2-B (real)"),
           Line2D([], [], color="#666", ls="--", marker="s", ms=3.4, lw=1.4,
                  markerfacecolor=SURFACE, label="RADIO DINOv2 head")]
    l1 = ax.legend(handles=sty, frameon=False, fontsize=fs - 1, labelcolor=INK2,
                   loc="lower right", handlelength=2.6)
    ax.add_artist(l1)
    ax.legend(handles=mod, frameon=False, fontsize=fs - 1, labelcolor=INK2,
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              handlelength=1.6, columnspacing=1.2)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}  ({w}x{h} in, base font {fs}pt)")


if __name__ == "__main__":
    main()
