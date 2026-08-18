"""One figure, two panels: the label-efficiency overview beside the DINOv2 pair.

Left  -- every encoder / readout space / modality worth comparing.
Right -- real DINOv2-B against AM-RADIO's imitation of it.

Both panels are redrawn from the JSONs rather than pasted from the existing
PDFs, so they share one axis style, one font size, and one legend treatment.

Colour is modality (blue RGB, orange Depth, green RGB+Depth) throughout; line
style and marker carry the encoder / readout space. Standard deviations are not
drawn -- the 1-shot spread is ~0.2 and swamps every gap shown; spread is
reported in tab:f1 and tab:spaces-*.

    python scripts/combined_overview.py            # full width, 7.0in
    python scripts/combined_overview.py --narrow   # 5.2in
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
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

# left panel: (source, key, modality, label, colour, ls, marker, filled)
LEFT = [
    ("ms", "dinov2", "rgb", "DINOv2 · RGB", C_RGB, "-", "o", True),
    ("ms", "dinov2", "depth", "DINOv2 · Depth", C_DEPTH, "-", "o", True),
    ("ms", "dinov2", "rgb+depth", "DINOv2 · RGB+D", C_BOTH, "-", "o", True),
    ("ss", "backbone", "rgb", "RADIO bb · RGB", C_RGB, "--", "s", False),
    ("ss", "backbone", "depth", "RADIO bb · Depth", C_DEPTH, "--", "s", False),
    ("ss", "backbone", "rgb+depth", "RADIO bb · RGB+D", C_BOTH, "--", "s", False),
    ("ss", "siglip", "rgb+depth", "RADIO SigLIP · RGB+D", C_BOTH, ":", "^", True),
    ("ss", "clip", "rgb", "RADIO CLIP · RGB", C_RGB, ":", "D", True),
]
MODES = [("rgb", "RGB", C_RGB), ("depth", "Depth", C_DEPTH),
         ("rgb+depth", "RGB+Depth", C_BOTH)]


def series_left(ms, ss, shots):
    out = []
    for src, key, mode, label, col, ls, mk, filled in LEFT:
        if src == "ms":
            y = [ms["summary"][key][mode][str(s)]["f1"] for s in shots]
        else:
            y = [float(np.mean(ss["results"][key][mode][str(s)])) for s in shots]
        out.append((label, col, ls, mk, filled, np.array(y)))
    return out


def style_axis(ax, shots, fs, xlabel=True):
    x = np.array(shots, float)
    ax.set_xscale("log")
    ax.set_xticks(shots)
    ax.set_xticklabels([str(s) for s in shots])
    ax.minorticks_off()
    ax.set_xlim(x[0] * 0.9, x[-1] * 1.08)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.grid(axis="y", lw=0.5)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel("annotated support images", color=INK2, fontsize=fs + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ms", type=Path, default=Path("reports/fewshot_multiseed.json"))
    ap.add_argument("--ss", type=Path, default=Path("reports/spaces_shots.json"))
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20, 40])
    ap.add_argument("--out", type=Path,
                    default=Path("paper/figures/overview_combined.pdf"))
    ap.add_argument("--narrow", action="store_true")
    ap.add_argument("--fs", type=float, default=10.0,
                    help="base point size; every other size is derived "
                         "from it (ticks fs, axis labels fs+1, legends fs-2.2)")
    args = ap.parse_args()

    ms = json.loads(args.ms.read_text())
    ss = json.loads(args.ss.read_text())
    shots, fs = args.shots, args.fs
    x = np.array(shots, float)

    plt.rcParams.update({
        "font.size": fs, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.5,
    })
    w = 5.2 if args.narrow else 7.0
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(w, w * 0.50))

    # ---------------------------------------------------------------- left
    lo, hi = 1.0, 0.0
    for label, col, ls, mk, filled, y in series_left(ms, ss, shots):
        axL.plot(x, y, ls, color=col, marker=mk, ms=3.2, lw=1.2,
                 markerfacecolor=col if filled else SURFACE,
                 markeredgecolor=col, markeredgewidth=0.85, label=label)
        lo, hi = min(lo, y.min()), max(hi, y.max())
    style_axis(axL, shots, fs)
    pad = 0.05 * (hi - lo)
    ylim = (lo - pad, hi + pad)          # panel (a) sets the shared vertical range
    axL.set_ylim(*ylim)
    axL.set_ylabel("F1", color=INK2, fontsize=fs + 1)
    # eight entries no longer fit inside the axes once the base size grows,
    # so the legend goes underneath rather than over the curves
    axL.legend(frameon=False, fontsize=fs - 2.2, labelcolor=INK2, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.20),
               handlelength=2.0, columnspacing=1.0, handletextpad=0.4,
               borderpad=0.2, labelspacing=0.3)

    # --------------------------------------------------------------- right
    lo, hi = 1.0, 0.0
    for key, label, col in MODES:
        real = np.array([ms["summary"]["dinov2"][key][str(s)]["f1"] for s in shots])
        head = np.array([np.mean(ss["results"]["dino_v2"][key][str(s)]) for s in shots])
        axR.plot(x, real, "-", color=col, marker="o", ms=3.2, lw=1.3)
        axR.plot(x, head, "--", color=col, marker="s", ms=3.2, lw=1.3,
                 markerfacecolor=SURFACE, markeredgecolor=col, markeredgewidth=0.85)
        lo, hi = min(lo, real.min(), head.min()), max(hi, real.max(), head.max())
    style_axis(axR, shots, fs)
    # (b) inherits (a)'s y-range so a height in one panel means the same in the
    # other; (b)'s own data is a strict subset of (a)'s range, so nothing clips
    axR.set_ylim(*ylim)
    # two compact legends: colour means modality, style means which encoder
    sty = [Line2D([], [], color="#666", ls="-", marker="o", ms=3.2, lw=1.3,
                  label="DINOv2-B (real)"),
           Line2D([], [], color="#666", ls="--", marker="s", ms=3.2, lw=1.3,
                  markerfacecolor=SURFACE, label="RADIO DINOv2 head")]
    mod = [Line2D([], [], color=c, lw=2.2, label=l) for _, l, c in MODES]
    l1 = axR.legend(handles=sty, frameon=False, fontsize=fs - 2.2, labelcolor=INK2,
                    loc="lower right", handlelength=2.2, borderpad=0.2,
                    labelspacing=0.25)
    axR.add_artist(l1)
    axR.legend(handles=mod, frameon=False, fontsize=fs - 2.2, labelcolor=INK2,
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.20),
               handlelength=1.4, columnspacing=1.2)

    for ax, tag in ((axL, "(a)"), (axR, "(b)")):
        ax.text(0.015, 0.985, tag, transform=ax.transAxes, fontsize=fs,
                color=INK, va="top", ha="left", fontweight="bold")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}  ({w:.1f}x{w*0.46:.1f} in, base font {fs}pt)")


if __name__ == "__main__":
    main()
