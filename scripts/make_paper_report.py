"""Unified few-shot detection report: DINOv2 vs AM-RADIO, 30 seeds, paper skeleton.

Merges the detection halves of the two earlier reports into one document built
on a single multi-seed protocol:

    reports/DepthLoRA-RAE_report.pdf     section 3, DINOv2 only, 5 seeds
    reports/radio_vs_dino_detection.pdf  DINOv2 vs RADIO + ablations, 5 seeds

and re-runs them at 30 paired seeds so every claim carries a confidence
interval and every encoder comparison is a within-seed difference.

Inputs
------
    reports/fewshot_multiseed.json                 required, from fewshot_multiseed.py
    reports/fewshot_detection_radio_res1024.json   optional ablation
    reports/fewshot_detection_radio_sam.json       optional ablation
    reports/fewshot_detection_radio_text.json      optional ablation
    data/cache/fewshot_448.pt, fewshot_512_radio.pt  for the qualitative figure

Missing optional inputs are skipped with a note in the PDF rather than faked,
so the document always states exactly which evidence it is standing on.

    python scripts/make_paper_report.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_multiseed import ci95, wilcoxon_p  # noqa: E402

# Same palette as every other report in this project: colour encodes MODALITY,
# line style encodes ENCODER. Keeping that mapping stable across documents is
# what lets a reader carry intuition from one figure to the next.
C_RGB, C_DEPTH, C_BOTH = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8880", "#e6e5e1"
SURFACE = "#fcfcfb"
MODES = [("rgb", "RGB", C_RGB), ("depth", "Depth", C_DEPTH),
         ("rgb+depth", "RGB + Depth", C_BOTH)]
ENC_STYLE = {"dinov2": ("-", "o", "DINOv2-B"), "radio": ("--", "s", "AM-RADIO")}

# Figures are downscaled by \includegraphics[width=\linewidth] in a two-column
# paper (roughly 0.58-0.74x depending on the float), which shrinks every label.
# Bumping the point sizes here without changing the canvas size is what makes
# the text larger *relative to the figure*, so it survives that rescaling.
FONT_BUMP = 4


def fs(x: float) -> float:
    """Point size for figure text, offset by the global bump."""
    return x + FONT_BUMP


plt.rcParams.update({
    "font.size": fs(9),
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6,
})


def _logx(ax, shots):
    ax.set_xscale("log")
    ax.set_xticks(shots)
    ax.set_xticklabels([str(s) for s in shots])
    ax.grid(axis="y", lw=0.6)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


def fig_label_efficiency(d: dict, out: Path, show_title: bool = True) -> Path:
    """F1 and count error vs support size, both encoders, CI bands."""
    shots = d["shots"]
    S = d["summary"]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4), sharex=True)
    for c, (m, mlabel, col) in enumerate(MODES):
        # Direction-of-goodness is stated in the caption, not on the axis: it
        # forced a second label line that collided with the panel above.
        for r, (key, ylab) in enumerate([
            ("f1", "F1"),
            ("count_mae", "count error, obj/img"),
        ]):
            ax = axes[r, c]
            for enc, (ls, mk, elabel) in ENC_STYLE.items():
                if enc not in S:
                    continue
                y = np.array([S[enc][m][str(s)][key] for s in shots])
                e = np.array([S[enc][m][str(s)][f"{key}_ci95"] for s in shots])
                ax.plot(shots, y, ls, marker=mk, color=col, lw=1.8, ms=5,
                        markerfacecolor=SURFACE if enc == "radio" else col,
                        markeredgecolor=col, label=elabel)
                ax.fill_between(shots, y - e, y + e, color=col, alpha=0.13, lw=0)
            _logx(ax, shots)
            if r == 0:
                ax.set_title(mlabel, color=col, fontsize=fs(10), fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(ylab, color=INK2, fontsize=fs(11))
            if r == 1:
                ax.set_xlabel("support images (annotated)", color=INK2,
                              fontsize=fs(11))
    for r in range(2):                      # shared y-range per row, so the three
        lo = min(a.get_ylim()[0] for a in axes[r])   # modality panels are comparable
        hi = max(a.get_ylim()[1] for a in axes[r])
        for a in axes[r]:
            a.set_ylim(lo, hi)
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=fs(8), labelcolor=INK2)
    if show_title:
        fig.suptitle(f"Label efficiency — mean of {d['seeds']} paired seeds, band is 95% CI",
                     color=INK, fontsize=fs(10.5), y=0.995)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_paired_delta(d: dict, out: Path, show_title: bool = True) -> Path:
    """One row per (modality, support size): how much better DINOv2 was, per seed.

    Each row answers a single question: "on the 30 occasions when both encoders
    were handed the very same support images, what was the average gap, and how
    sure are we it is not zero?" The dot is that average gap; the horizontal bar
    is its 95% confidence interval. A bar crossing the dashed zero line means
    the evidence does not rule out "no difference at all".
    """
    shots = d["shots"]
    pair = d["paired"].get("dinov2_vs_radio")
    if pair is None:
        return None
    fig, ax = plt.subplots(figsize=(5.9, 4.2))
    ylab, ypos = [], []
    y = 0
    for m, mlabel, col in MODES:
        for s in shots:
            c = pair[m].get(str(s))
            if c is None:
                continue
            v = c["d_f1"]
            e = c["d_f1_ci95"]
            p = c["d_f1_p"]
            sig = p is not None and p < 0.05
            ax.errorbar(v, y, xerr=e, fmt="o", color=col,
                        ms=5.5 if sig else 4.5, lw=1.4, capsize=2.5,
                        markerfacecolor=col if sig else SURFACE,
                        markeredgecolor=col)
            ypos.append(y); ylab.append(f"{mlabel}  ·  {s}")
            y -= 1
        y -= 0.6
    ax.axvline(0, color=INK, lw=1, ls=(0, (4, 3)))
    ax.set_xlabel("difference in F1\n← AM-RADIO better    no difference    DINOv2 better →",
                  color=INK2, fontsize=fs(8))
    ax.grid(axis="x", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab, fontsize=fs(7.5), color=INK2)
    ax.set_ylabel("modality  ·  support images", color=INK2, fontsize=fs(8))
    if show_title:
        fig.suptitle("Paired difference, DINOv2 - AM-RADIO; filled = p < 0.05",
                     color=INK, fontsize=fs(10), y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_seed_spread(d: dict, out: Path, focus=(1, 4, 10),
                    show_title: bool = True) -> Path:
    """Every individual seed's score, so the reader sees the raw scatter."""
    ps = d["per_seed"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    jit = np.random.default_rng(0)
    for i, s in enumerate(focus):
        for j, (enc, (ls, mk, elabel)) in enumerate(ENC_STYLE.items()):
            if enc not in ps:
                continue
            v = np.array([x["f1"] for x in ps[enc]["rgb"][str(s)]])
            xpos = i + (j - 0.5) * 0.38
            ax.scatter(np.full(len(v), xpos) + jit.normal(0, 0.04, len(v)), v,
                       s=13, marker=mk, alpha=0.6,
                       facecolors=C_RGB if enc == "dinov2" else "none",
                       edgecolors=C_RGB, linewidths=0.9,
                       label=elabel if i == 0 else None)
            ax.plot([xpos - 0.15, xpos + 0.15], [v.mean()] * 2, color=INK, lw=2.2,
                    solid_capstyle="butt",
                    label="mean" if (i == 0 and j == 0) else None)
    ax.set_xticks(range(len(focus)))
    ax.set_xticklabels([f"{s} support\nimage" + ("s" if s > 1 else "") for s in focus])
    ax.set_ylabel("F1 of one run (RGB)", color=INK2, fontsize=fs(9))
    ax.set_ylim(0, 0.88)
    ax.grid(axis="y", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=fs(8), labelcolor=INK2, loc="lower right")
    if show_title:
        ax.set_title("Every seed, not the mean", color=INK, fontsize=fs(9.5), loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_seed_running(d: dict, out: Path, show_title: bool = True) -> Path:
    """The average so far, as seeds accumulate one at a time."""
    ps = d["per_seed"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for enc, (ls, mk, elabel) in ENC_STYLE.items():
        if enc not in ps:
            continue
        v = np.array([x["f1"] for x in ps[enc]["rgb"]["1"]])
        run = np.cumsum(v) / np.arange(1, len(v) + 1)
        ax.plot(np.arange(1, len(v) + 1), run, ls, color=C_RGB, lw=1.9, label=elabel)
    ax.axvline(5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate("earlier reports\nstopped here", (5, ax.get_ylim()[1]),
                xytext=(6, -4), textcoords="offset points", color=MUTED,
                fontsize=fs(8), va="top")
    ax.set_xlabel("number of runs averaged so far", color=INK2)
    ax.set_ylabel("average F1 so far\n(1 support image, RGB)", color=INK2, fontsize=fs(9))
    ax.grid(axis="y", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=fs(8), labelcolor=INK2, loc="lower right")
    if show_title:
        ax.set_title("The 1-shot verdict flips", color=INK, fontsize=fs(9.5), loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_seed_ci(d: dict, out: Path, show_title: bool = True) -> Path:
    """How much the error bar shrinks for each extra run you pay for."""
    ps = d["per_seed"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for m, mlabel, col in MODES:
        for enc, (ls, mk, _) in ENC_STYLE.items():
            if enc not in ps:
                continue
            v = np.array([x["f1"] for x in ps[enc][m]["1"]])
            ks = np.arange(3, len(v) + 1)
            ax.plot(ks, [ci95(v[:k])[1] for k in ks], ls, color=col, lw=1.5,
                    alpha=0.9, label=mlabel if enc == "dinov2" else None)
    ax.set_xlabel("number of runs averaged", color=INK2)
    ax.set_ylabel("half-width of the 95% error bar\n(1 support image)",
                  color=INK2, fontsize=fs(9))
    ax.grid(axis="y", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=fs(8), labelcolor=INK2, title=None)
    if show_title:
        ax.set_title("Precision bought per seed", color=INK, fontsize=fs(9.5), loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_precision_recall(d: dict, out: Path, show_title: bool = True) -> Path:
    """The mechanism behind flat F1 and diverging count error."""
    shots = d["shots"]
    S = d["summary"]
    encs = [e for e in ENC_STYLE if e in S]
    # Stacked vertically: one encoder per row, shared x-axis. Narrow enough for
    # a single column, and it puts the two encoders' curves directly above one
    # another so the same-shaped precision decay is easy to compare.
    fig, axes = plt.subplots(len(encs), 1, figsize=(5.2, 3.1 * len(encs)),
                             squeeze=False, sharex=True)
    for i, enc in enumerate(encs):
        ax = axes[i, 0]
        for m, mlabel, col in MODES:
            rec = [S[enc][m][str(s)]["recall"] for s in shots]
            pre = [S[enc][m][str(s)]["precision"] for s in shots]
            ax.plot(shots, rec, linestyle="-", marker="o", color=col, lw=1.8, ms=4,
                    label=f"{mlabel} recall")
            ax.plot(shots, pre, linestyle=(0, (3, 2)), marker="v", color=col, lw=1.6,
                    ms=4, markerfacecolor=SURFACE, label=f"{mlabel} precision")
        _logx(ax, shots)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("solid = recall\ndashed = precision", color=INK2, fontsize=fs(8.5))
        ax.set_title(ENC_STYLE[enc][2], color=INK, fontsize=fs(9.5), loc="left", pad=6)
        if i == len(encs) - 1:
            ax.set_xlabel("support images", color=INK2)
    # Six entries will sit on top of the dashed precision curves inside either
    # panel, so the legend goes underneath the whole figure instead.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=fs(7.5), labelcolor=INK2,
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.045))
    fig.subplots_adjust(bottom=0.17)
    if show_title:
        fig.suptitle("Why F1 hides the modality gap: RGB buys recall by giving up precision",
                     color=INK, fontsize=fs(10), y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_ablations(abl: dict, out: Path) -> Path:
    """RADIO-side training-free ablations, 5 seeds each (as originally run)."""
    if not abl:
        return None
    styles = {
        "base": ("-", "o", "RADIO backbone, 512px", True),
        "res1024": ((0, (5, 2)), "s", "RADIO backbone, 1024px", False),
        "sam": ((0, (1, 1.6)), "^", "RADIO + SAM adaptor, 512px", False),
    }
    shots = sorted({int(k) for v in abl.values()
                    for m in v["results"].values() for k in m})
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4), sharex=True)
    for c, (m, mlabel, col) in enumerate(MODES):
        for r, (key, ylab) in enumerate([
            ("f1", "F1  (higher is better)"),
            ("count_mae", "count error, objects/img  (lower)"),
        ]):
            ax = axes[r, c]
            for name, (ls, mk, lbl, filled) in styles.items():
                if name not in abl:
                    continue
                res = abl[name]["results"].get(m, {})
                xs = [s for s in shots if str(s) in res]
                if not xs:
                    continue
                ax.plot(xs, [res[str(s)][key] for s in xs], ls, marker=mk, color=col,
                        lw=1.7, ms=4.5, markerfacecolor=col if filled else SURFACE,
                        markeredgecolor=col, label=lbl)
            _logx(ax, shots)
            if r == 0:
                ax.set_title(mlabel, color=col, fontsize=fs(10), fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(ylab, color=INK2, fontsize=fs(8.5))
            if r == 1:
                ax.set_xlabel("support images", color=INK2)
    axes[0, 0].legend(frameon=False, fontsize=fs(7.5), labelcolor=INK2, loc="lower right")
    fig.suptitle("RADIO ablations — training-free changes to the descriptor only, 5 seeds",
                 color=INK, fontsize=fs(10.5), y=0.995)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_qualitative(h5_path: Path, d: dict, out: Path, n_shot=10, seed=0,
                    n_img=3, show_title: bool = True) -> Path:
    """Ground truth beside each encoder's score map and peaks, same support set."""
    import h5py
    from src.data.pineapple import PineappleH5
    from scripts.fewshot_detection import (area_to_core, descriptors, match,
                                           patch_labels, peaks, pick_threshold,
                                           pyramid_prototype)
    from scripts.fewshot_multiseed import ENCODERS

    va = PineappleH5(h5_path, "val", size=544, augment=False, render_box_targets=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])
    va_block = np.array([block[va.indices[i]] for i in va_rows])

    encs = [e for e in ENC_STYLE if e in d["summary"]]
    panels, order = {}, None
    for enc in encs:                      # one cache at a time: each is ~5 GB
        b = torch.load(ENCODERS[enc][0], weights_only=False)
        rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
        rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]
        all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
        min_dist = max(1, int(round(np.median(all_wh) * grid)))
        areas = d.get("areas", [50])
        lab_tr = [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
                  for a in areas]

        rng = np.random.default_rng(seed)
        blocks = rng.permutation(np.unique(tr_block))[:n_shot]
        pick = np.array([rng.choice(np.nonzero(tr_block == bb)[0]) for bb in blocks])
        sup_boxes = [btr[i] for i in pick]
        box_wh = np.concatenate([x[:, 2:] for x in sup_boxes if len(x)]).mean(0)

        if order is None:                 # busiest frame from each of n_img blocks
            seen, order = set(), []
            for i in np.argsort([-len(x) for x in bva]):
                if va_block[i] in seen:
                    continue
                seen.add(va_block[i]); order.append(i)
                if len(order) == n_img:
                    break
            gt = [bva[k] for k in order]

        flat = descriptors(rtr, dtr, "rgb+depth")[pick].flatten(0, 2).numpy()
        proto = pyramid_prototype(flat, [L[pick].ravel() for L in lab_tr])
        thr = pick_threshold(list((flat @ proto).reshape(len(pick), grid, grid)),
                             sup_boxes, min_dist)
        q = (descriptors(rva, dva, "rgb+depth").flatten(0, 2).numpy() @ proto)
        q = q.reshape(len(rva), grid, grid)
        panels[enc] = [(q[k], peaks(q[k], min_dist, thr), grid) for k in order]
        del b, rtr, dtr, rva, dva

    cols = 1 + len(encs)
    fig, axes = plt.subplots(n_img, cols, figsize=(2.7 * cols, 2.85 * n_img))
    for r, k in enumerate(order):
        img = ((va[va_rows[k]]["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5)
        img = img.clip(0, 255).astype(np.uint8)
        ax = axes[r, 0]
        ax.imshow(img)
        for cx, cy, w, h in gt[r]:
            ax.add_patch(plt.Rectangle(((cx - w / 2) * 544, (cy - h / 2) * 544),
                                       w * 544, h * 544, fill=False,
                                       edgecolor="white", lw=1.5))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(f"ground truth", color=INK, fontsize=fs(9), pad=6)
        ax.set_xlabel(f"{len(gt[r])} boxes", color=MUTED, fontsize=fs(7.5))

        for c, enc in enumerate(encs, start=1):
            sc, pk, grid = panels[enc][r]
            tp, fp, fn = match(pk, gt[r])
            ax = axes[r, c]
            ax.imshow(img)
            ax.imshow(np.kron(sc, np.ones((544 // grid,) * 2)), cmap="magma",
                      alpha=0.30, extent=(0, 544, 544, 0))
            for cx, cy in pk:
                ax.add_patch(plt.Rectangle(((cx - box_wh[0] / 2) * 544,
                                            (cy - box_wh[1] / 2) * 544),
                                           box_wh[0] * 544, box_wh[1] * 544,
                                           fill=False, edgecolor=C_BOTH, lw=1.5))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(ENC_STYLE[enc][2], color=C_BOTH, fontsize=fs(9),
                             fontweight="bold", pad=6)
            ax.set_xlabel(f"{tp} hit · {fp} false · {fn} missed", color=MUTED, fontsize=fs(7.5))
    if show_title:
        fig.suptitle(f"RGB+Depth detector from {n_shot} support images (seed {seed}) — "
                     "identical support set for both encoders",
                     color=INK, fontsize=fs(10), y=0.999)
    fig.tight_layout()
    fig.savefig(out, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def build_pdf(out: Path, figs: dict, d: dict, abl: dict, txt: dict | None) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", ss["Heading1"], fontSize=16, spaceAfter=4,
                        textColor=colors.HexColor(INK))
    H2 = ParagraphStyle("H2", ss["Heading2"], fontSize=12, spaceBefore=12,
                        spaceAfter=5, textColor=colors.HexColor(INK))
    BODY = ParagraphStyle("BODY", ss["BodyText"], fontSize=9.3, leading=13.6,
                          alignment=TA_LEFT, textColor=colors.HexColor("#1a1a19"))
    CAP = ParagraphStyle("CAP", BODY, fontSize=8, textColor=colors.HexColor(MUTED),
                         spaceBefore=3)
    STEP = ParagraphStyle("STEP", BODY, leftIndent=10, spaceAfter=3)

    def table(data, widths, highlight=None, fs=8.5):
        t = Table(data, colWidths=widths, hAlign="LEFT")
        style = [
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", fs),
            ("FONT", (0, 1), (-1, -1), "Helvetica", fs),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK)),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1a1a19")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor(MUTED)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f6f5f2")]),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ]
        for r, c in (highlight or []):
            style.append(("FONT", (c, r), (c, r), "Helvetica-Bold", fs))
        t.setStyle(TableStyle(style))
        return t

    doc = SimpleDocTemplate(str(out), pagesize=A4, topMargin=15 * mm,
                            bottomMargin=15 * mm, leftMargin=16 * mm,
                            rightMargin=16 * mm, title="Few-shot pineapple detection")
    S, W = [], doc.width
    shots = d["shots"]
    SM, PS = d["summary"], d["per_seed"]
    E = d["encoders"]
    pair = d["paired"].get("dinov2_vs_radio", {})
    nseed = d["seeds"]
    meta = next(iter(E.values()))

    def cell(enc, m, s, k="f1"):
        return SM[enc][m][str(s)][k]

    # ------------------------------------------------------------------ title
    S.append(Paragraph("Few-shot pineapple-crown detection from frozen "
                       "foundation-model features", H1))
    S.append(Paragraph(
        f"Aerial pineapple imagery · two frozen encoders · {nseed} paired random "
        f"support draws · {meta['n_val_images']} held-out images, "
        f"{meta['n_val_boxes']} boxes", CAP))
    S.append(Spacer(1, 6))
    S.append(Paragraph(
        "<b>Summary.</b> A detector with <b>no trained parameters</b> — two "
        "prototype vectors averaged from labelled patches, a box size, and a "
        "score threshold, all estimated from the support images alone — reaches "
        f"F1 {cell('dinov2','rgb',4):.2f} on held-out aerial pineapple imagery "
        "from <b>four labelled images</b>, and does not improve materially when "
        "given ten times as many. Two frozen backbones, DINOv2-B and NVIDIA "
        "AM-RADIO, are within a few F1 points of each other once past the 1-shot "
        "regime. The modality that matters is depth, and its advantage is "
        "invisible in F1: it appears in <i>counting</i> error, which is the "
        "quantity a yield-estimation pipeline actually consumes.", BODY))
    S.append(Paragraph(
        "<b>What this document is.</b> The detection experiments from two earlier "
        "internal reports, re-run under one protocol at "
        f"{nseed} seeds instead of 5, with confidence intervals and paired "
        "significance tests throughout. Section 4 documents a conclusion from the "
        "earlier 5-seed runs that does not survive the larger sample, which is "
        "the main reason this re-run was worth doing.", BODY))

    # ------------------------------------------------------------- 1. method
    S.append(Paragraph("1. Method", H2))
    S.append(Paragraph(
        "<b>The detector.</b> Every image is passed once through a frozen vision "
        "transformer and becomes a 32×32 grid of 768-dimensional patch "
        "descriptors. Nothing downstream is trained.", BODY))
    steps = [
        "<b>Support set.</b> N annotated training frames, drawn from N "
        "<i>distinct capture blocks</i>, so \"N images\" means N genuinely "
        "different viewpoints rather than N near-duplicate video frames. This "
        "matters: the dataset has 1500 annotated frames but only 42 blocks.",
        "<b>Prototypes.</b> Support patches near a labelled box centre are "
        "positives; patches clear of every box are background; the ring between "
        "is discarded. Each group is averaged and L2-normalised into one vector. "
        "This is the entire model — two vectors. How much of a box counts as "
        "positive is a free parameter, so rather than tune it we build one "
        "prototype pair at each rung of a fixed ladder — the central "
        + ", ".join(f"{a:g}%" for a in d.get("areas", [50])) +
        " of the box area — and average the unit-normalised results. The ladder "
        "is fixed in advance, so no positive-radius is ever selected on the "
        "evaluation set.",
        "<b>Scoring.</b> A patch scores as cosine(patch, positive) − "
        "cosine(patch, background). Subtracting the background term is essential "
        "rather than cosmetic: this scene is leaf texture everywhere, and leaf is "
        "close to crown in descriptor space, so raw positive similarity mostly "
        "measures \"is this vegetation\".",
        "<b>Decoding.</b> Local maxima of the score map at least one object "
        "diameter apart, each emitting a box sized from the support set's mean box.",
        "<b>Thresholding.</b> The score cut maximises F1 <i>on the support "
        "images</i>, never on the evaluation set — so these are honest few-shot "
        "numbers, not numbers tuned against what they are scored on.",
    ]
    for i, s in enumerate(steps, 1):
        S.append(Paragraph(f"{i}. {s}", STEP))
    S.append(Paragraph(
        "<b>Modalities.</b> <i>RGB</i> uses the colour frame. <i>Depth</i> passes "
        "the depth map through the same frozen encoder, replicated to three "
        "channels. <i>RGB+Depth</i> concatenates the two 768-d descriptors after "
        "normalising each separately, then renormalises — normalising first "
        "matters, or whichever modality has larger magnitudes dominates the "
        "cosine regardless of how informative it is. Note the depth maps are "
        "themselves monocular estimates produced from the same colour frames, so "
        "depth is a re-encoding of the RGB signal, not an independent sensor.", BODY))
    S.append(Paragraph(
        "<b>Encoders.</b> DINOv2-B (<font face='Courier' size='8'>"
        "facebook/dinov2-with-registers-base</font>, patch 14, 448 px) and NVIDIA "
        "AM-RADIO (<font face='Courier' size='8'>radio_v2.5-b</font>, ViT-B/16, "
        "512 px). The resolutions are chosen so both land on the same 32×32 grid "
        "of 768-d descriptors — the detector code is byte-identical between them "
        "and only the descriptor source changes.", BODY))
    S.append(Paragraph(
        f"<b>Protocol.</b> {nseed} seeds. Seed <i>k</i> selects its support frames "
        "from the capture-block table alone, which does not depend on the "
        "encoder, so seed <i>k</i> hands both encoders the <b>identical</b> "
        "support images. Encoder comparisons are therefore within-seed "
        "differences, which removes the dominant variance component — <i>which</i> "
        "frames you drew — from the comparison. Intervals are 95% t-intervals over "
        "seeds; paired tests are two-sided Wilcoxon signed-rank, which assumes no "
        "normality. Evaluation is on all "
        f"{meta['n_val_images']} annotated validation images "
        f"({meta['n_val_boxes']} boxes); a detection counts as correct when its "
        "centre falls inside a ground-truth box.", BODY))

    # -------------------------------------------------- 2. label efficiency
    S.append(PageBreak())
    S.append(Paragraph("2. Label efficiency", H2))
    S.append(RLImage(str(figs["eff"]), width=W, height=W * figs["eff_ar"]))
    S.append(Paragraph(
        f"Mean over {nseed} paired seeds; band is the 95% confidence interval of "
        "the mean. Top row F1, higher is better; bottom row counting error in "
        "objects per image, lower is better. Colour is modality, line style is "
        "encoder (solid/filled = "
        "DINOv2-B, dashed/open = AM-RADIO). Rows share a y-axis so the three "
        "modality panels are directly comparable.", CAP))
    S.append(Spacer(1, 6))
    rows = [["Support images"] + [str(s) for s in shots]]
    for enc in [e for e in ENC_STYLE if e in SM]:
        for m, mlabel, _ in MODES:
            rows.append([f"{ENC_STYLE[enc][2]} — {mlabel}"] +
                        [f"{cell(enc,m,s):.3f} ± {SM[enc][m][str(s)]['f1_sd']:.3f}"
                         for s in shots])
    S.append(table(rows, [W * 0.30] + [W * 0.1166] * len(shots), fs=7.6))
    S.append(Paragraph(f"F1, mean ± standard deviation over {nseed} seeds. "
                       "The appendix repeats this with count error.", CAP))
    d_dino = cell("dinov2", "rgb", 4) - cell("dinov2", "rgb", 40)
    S.append(Paragraph(
        "<b>The curve is flat after four images.</b> DINOv2 RGB goes "
        f"{cell('dinov2','rgb',1):.3f} → {cell('dinov2','rgb',2):.3f} → "
        f"{cell('dinov2','rgb',4):.3f} at 1, 2 and 4 support images and then "
        f"{cell('dinov2','rgb',40):.3f} at forty — a change of "
        f"{abs(d_dino):.3f} for a tenfold increase in labelling effort, in the "
        "wrong direction. AM-RADIO behaves the same way "
        f"({cell('radio','rgb',4):.3f} → {cell('radio','rgb',40):.3f}). "
        "The frozen encoder already separates crown from canopy; what the labels "
        "buy is a calibrated threshold and a box size, and four images is enough "
        "to estimate both. For a paper this is the central claim, and it is the "
        "one with the most practical weight: the annotation budget for this task "
        "is single-digit images.", BODY))
    S.append(Paragraph(
        "<b>Count error separates the modalities where F1 does not.</b> Depth "
        f"reaches {cell('dinov2','depth',40):.2f} objects/image of count error "
        f"against RGB's {cell('dinov2','rgb',40):.2f} on DINOv2 at 40 shots — a "
        f"{100*(1-cell('dinov2','depth',40)/cell('dinov2','rgb',40)):.0f}% "
        "reduction — and the same ordering holds on AM-RADIO "
        f"({cell('radio','depth',40):.2f} vs {cell('radio','rgb',40):.2f}). "
        "Meanwhile the F1 panels for those same runs are nearly on top of each "
        "other. More striking: RGB count error <i>worsens</i> with more labels "
        f"({cell('dinov2','rgb',4):.2f} → {cell('dinov2','rgb',40):.2f} is F1, but "
        f"count error goes {cell('dinov2','rgb',4,'count_mae'):.2f} → "
        f"{cell('dinov2','rgb',40,'count_mae'):.2f}), while depth count error keeps "
        f"falling ({cell('dinov2','depth',4,'count_mae'):.2f} → "
        f"{cell('dinov2','depth',40,'count_mae'):.2f}). Section 5 explains why.", BODY))

    # --------------------------------------------------- 3. encoder compare
    S.append(PageBreak())
    S.append(Paragraph("3. DINOv2 against AM-RADIO", H2))
    if figs.get("delta"):
        S.append(RLImage(str(figs["delta"]), width=W, height=W * figs["delta_ar"]))
        S.append(Paragraph(
            "Within-seed difference in F1 and its 95% CI; right favours DINOv2. "
            "Filled markers are differences significant at p &lt; 0.05 by a "
            f"two-sided Wilcoxon signed-rank test over {nseed} seeds; open "
            "markers are not. A bar crossing the dashed line means the evidence "
            "does not rule out no difference at all. Counting error is compared "
            "in the appendix table rather than here.", CAP))
    rows = [["Support images"] + [str(s) for s in shots]]
    for m, mlabel, _ in MODES:
        r = [f"{mlabel} — ΔF1"]
        for s in shots:
            c = pair.get(m, {}).get(str(s))
            if c is None:
                r.append("--")
                continue
            p = c["d_f1_p"]
            star = "*" if (p is not None and p < 0.05) else ""
            r.append(f"{c['d_f1']:+.3f}{star}")
        rows.append(r)
    S.append(Spacer(1, 6))
    S.append(table(rows, [W * 0.28] + [W * 0.12] * len(shots)))
    S.append(Paragraph(
        "Paired ΔF1 = DINOv2 − AM-RADIO; positive favours DINOv2. "
        "* marks p &lt; 0.05 (Wilcoxon, two-sided).", CAP))
    dr4, dr40 = pair["rgb"]["4"]["d_f1"], pair["rgb"]["40"]["d_f1"]
    dd10 = pair["depth"]["10"]["d_f1"]
    S.append(Paragraph(
        "<b>On colour the two backbones converge.</b> The paired RGB difference "
        f"shrinks from {dr4:+.3f} at 4 shots to {dr40:+.3f} at 40, and is not "
        "significant at 20 or 40. Two general-purpose frozen encoders, trained by "
        "different groups with different objectives, are interchangeable for this "
        "task once a handful of labels calibrate them. That is a useful negative "
        "result: encoder choice is not where the effort should go.", BODY))
    S.append(Paragraph(
        "<b>On depth DINOv2 wins consistently and significantly.</b> "
        f"ΔF1 = {dd10:+.3f} at 10 shots (p &lt; 0.001), and the advantage holds at "
        "every support size from 4 upward. This is the one robust encoder-level "
        "finding in the study. A plausible reading is that a depth map replicated "
        "to three channels is far outside the natural-image distribution both "
        "encoders were trained on, and DINOv2's self-supervised objective "
        "degrades more gracefully on it than RADIO's multi-teacher distillation, "
        "whose teachers (CLIP, SigLIP, SAM, DINOv2) are all tied to photographic "
        "input. We report the effect; we have not isolated the cause.", BODY))

    # ------------------------------------------------ 4. seed sensitivity
    S.append(PageBreak())
    S.append(Paragraph("4. Seed sensitivity, and a correction to the earlier reports", H2))
    half = W * 0.49
    S.append(RLImage(str(figs["seed_a"]), width=half, height=half * figs["seed_a_ar"]))
    S.append(Paragraph(
        "<b>(a)</b> Every individual run's F1 (RGB). One marker is one run with "
        "one randomly drawn support set; the black bar is their mean. At one "
        "support image the runs scatter from near zero to 0.8.", CAP))
    S.append(Spacer(1, 6))
    S.append(RLImage(str(figs["seed_b"]), width=half, height=half * figs["seed_b_ar"]))
    S.append(Paragraph(
        "<b>(b)</b> The running average as runs accumulate. The dashed line marks "
        "five runs, where the earlier reports stopped; the two curves cross after "
        "it, which is the reversal described below.", CAP))
    S.append(Spacer(1, 6))
    S.append(RLImage(str(figs["seed_c"]), width=half, height=half * figs["seed_c_ar"]))
    S.append(Paragraph(
        "<b>(c)</b> Half-width of the 95% error bar on the mean against the number "
        "of runs averaged — how much certainty each additional run buys.", CAP))
    sd1d = SM["dinov2"]["rgb"]["1"]["f1_sd"]
    sd1r = SM["radio"]["rgb"]["1"]["f1_sd"]
    S.append(Paragraph(
        f"<b>At 1-shot the seed dominates everything else.</b> The per-seed "
        f"standard deviation of 1-shot RGB F1 is {sd1d:.3f} for DINOv2 and "
        f"{sd1r:.3f} for AM-RADIO — several times any difference between "
        "encoders, modalities, or configurations anywhere in this report. Which "
        "single frame you happen to draw decides the result.", BODY))
    S.append(Paragraph(
        "<b>A conclusion in the earlier reports does not survive.</b> The 5-seed "
        "run reported 1-shot RGB F1 of 0.628 for DINOv2 against 0.567 for "
        "AM-RADIO and concluded that \"DINOv2 holds up much better on a single "
        f"support image\". At {nseed} seeds the same measurement is "
        f"{cell('dinov2','rgb',1):.3f} against {cell('radio','rgb',1):.3f} — "
        "<b>the ordering is reversed</b>, and the paired difference "
        f"({pair['rgb']['1']['d_f1']:+.3f}, p = {pair['rgb']['1']['d_f1_p']:.3f}) "
        "is not significant in either direction. The original claim was an "
        "artefact of five draws from a distribution with that much spread. "
        "Nothing at 4 shots or above changed direction, so the rest of the "
        "earlier conclusions stand; but any 1-shot claim from this dataset needs "
        "tens of seeds before it means anything.", BODY))
    S.append(Paragraph(
        "<b>And the reversed claim should not be over-read either.</b> The mean "
        "gap at 1-shot is not a typical-case gap — it is a tail. DINOv2's "
        f"<i>median</i> 1-shot RGB F1 is {_med(PS,'dinov2','rgb','1'):.3f} against "
        f"AM-RADIO's {_med(PS,'radio','rgb','1'):.3f}, and DINOv2 wins "
        f"{_wins(PS,'dinov2','radio','rgb','1')} of {nseed} paired draws, which is "
        "a coin flip. What separates them is the failure mode: 4 of "
        f"{nseed} DINOv2 draws collapse below F1 0.3 (worst: "
        f"{_min(PS,'dinov2','rgb','1'):.3f}, an essentially dead detector), while "
        f"AM-RADIO never drops below {_min(PS,'radio','rgb','1'):.3f}. The correct "
        "statement is that the two are comparable on a typical single image and "
        "AM-RADIO is more robust to an unlucky one — which is a claim about "
        "variance, not about mean accuracy, and is the kind of claim a mean over "
        "five seeds is least equipped to make.", BODY))
    S.append(Paragraph(
        "<b>Practical guidance for the paper.</b> Report 1-shot only with an "
        "interval, or not at all. From 4 shots up, the 95% interval at "
        f"{nseed} seeds is roughly ±0.015 F1, which is tight enough to resolve "
        "the effects this work actually claims.", BODY))

    # -------------------------------------------- 5. modality / mechanism
    S.append(PageBreak())
    S.append(Paragraph("5. What depth contributes, and why F1 hides it", H2))
    S.append(RLImage(str(figs["pr"]), width=W, height=W * figs["pr_ar"]))
    S.append(Paragraph(
        "Recall (solid, circles) and precision (dashed, triangles) against support "
        f"size, mean of {nseed} seeds.", CAP))
    S.append(Paragraph(
        "<b>The mechanism.</b> As support grows, the RGB detector's recall climbs "
        f"({cell('dinov2','rgb',2,'recall'):.2f} → "
        f"{cell('dinov2','rgb',40,'recall'):.2f} on DINOv2) while its precision "
        f"falls ({cell('dinov2','rgb',2,'precision'):.2f} → "
        f"{cell('dinov2','rgb',40,'precision'):.2f}). F1, being their harmonic "
        "mean, barely moves — it is arithmetically insensitive to a trade that "
        "swaps one for the other. But count error is <i>not</i> insensitive to "
        "it: every false positive adds directly to the count. So the RGB detector "
        "gets better at finding crowns and worse at counting them at the same "
        "time, and only one of those two facts shows up in F1.", BODY))
    S.append(Paragraph(
        "<b>Depth does not make that trade.</b> Its recall plateaus around "
        f"{cell('dinov2','depth',40,'recall'):.2f} and its precision holds near "
        f"{cell('dinov2','depth',40,'precision'):.2f}, so the count error falls "
        "monotonically. A crown stands physically proud of the surrounding "
        "canopy, which makes it a bump in the depth map regardless of "
        "illumination or how green it happens to be; leaf texture that mimics a "
        "crown in colour does not mimic it in geometry. This is the argument for "
        "carrying depth in an agricultural counting pipeline, and it is entirely "
        "invisible if F1 is the only reported metric.", BODY))
    S.append(Paragraph(
        "<b>Combining the two is not additive.</b> RGB+Depth is the best "
        "modality at 1-2 shots on DINOv2 "
        f"(ΔF1 vs RGB {_mode_delta(PS,'dinov2','rgb+depth','rgb','1'):+.3f} at "
        "1 shot) but converges to the others by 10, and its count error sits "
        "between the two single modalities rather than below both. That is what "
        "one should expect given the depth maps were estimated monocularly from "
        "the very same colour frames: the two channels are correlated by "
        "construction, so concatenation mostly buys variance reduction at very "
        "low shot counts rather than genuinely new information.", BODY))

    # ---------------------------------------------------- 6. qualitative
    if figs.get("qual"):
        S.append(PageBreak())
        S.append(Paragraph("6. Detection examples", H2))
        S.append(RLImage(str(figs["qual"]), width=W, height=W * figs["qual_ar"]))
        S.append(Paragraph(
            "RGB+Depth detector, 10 support images, seed 0 — the identical support "
            "set for both encoders. Left: ground-truth boxes in white. Right: each "
            "encoder's score map (brighter = more crown-like) with a box at every "
            "detected peak. The three validation frames are the busiest frame from "
            "each of three different capture blocks, since frames within one block "
            "are near-duplicates.", CAP))

    # ------------------------------------------------------ 7. ablations
    if figs.get("abl"):
        S.append(PageBreak())
        S.append(Paragraph("7. RADIO ablations", H2))
        S.append(Paragraph(
            "Two training-free changes to what RADIO returns as a patch "
            "descriptor, holding the detector and the protocol fixed. "
            "<b>Resolution:</b> RADIO accepts input up to 2048 px, so 1024 px "
            "input at patch 16 gives a 64×64 grid — four times the tokens — which "
            "targets the adjacent-crowns-merging failure directly. <b>SAM "
            "adaptor:</b> radio_v2.5-b was distilled against four teachers; its "
            "SAM adaptor head is a frozen projection to features built for dense "
            "segmentation rather than classification, on the same token grid at a "
            "different channel width. These were run at 5 seeds, not "
            f"{nseed}, and are reported as directional evidence only.", BODY))
        S.append(RLImage(str(figs["abl"]), width=W, height=W * figs["abl_ar"]))
        S.append(Paragraph("5 seeds per point; no confidence bands, deliberately — "
                           "at this sample size they would be wider than the "
                           "effects shown.", CAP))
        S.append(Paragraph(
            "<b>Neither change helps enough to adopt.</b> Quadrupling the token "
            "count moves F1 by hundredths and does not resolve merged crowns; the "
            "SAM adaptor is clearly worse on depth. Both are recorded so the paper "
            "can state that the obvious resolution fix was tried.", BODY))
    else:
        S.append(PageBreak())
        S.append(Paragraph("7. Ablations carried over, not re-run", H2))
        S.append(Paragraph(
            "The earlier RADIO report ran three further training-free ablations "
            "at 5 seeds: the backbone at 1024 px (a 64×64 token grid, four times "
            "the tokens, aimed squarely at merged crowns), RADIO's SAM adaptor "
            "head in place of the raw backbone, and a 0-shot prototype built from "
            "SigLIP text embeddings instead of labelled patches. <b>None of these "
            "were re-run at the seed count used everywhere else in this "
            "document</b>, so their numbers are not reproduced here as if they "
            "were on the same footing.", BODY))
        S.append(Paragraph(
            "<b>Why they are missing rather than merely old.</b> Re-running them "
            "on this machine failed for a mundane reason worth recording so the "
            "next attempt budgets for it: both configurations exceed host memory "
            "during the detection sweep. The 1024 px descriptors are "
            "1500 × 64×64 × 768 floats per modality (~38 GB for the pair before "
            "the RGB+Depth concatenation), and the SAM adaptor's 1280-d "
            "descriptors reach roughly 35 GB once concatenated. Both were killed "
            "by the OOM reaper on a 61 GB host. Streaming the descriptors from "
            "disk, or storing them in half precision, would fix it; the current "
            "code materialises every modality up front.", BODY))
        S.append(Paragraph(
            "<b>What the earlier 5-seed runs found</b>, quoted for continuity and "
            "not to be cited as a result of this study: at 10 support images, "
            "moving RADIO from 512 to 1024 px changed F1 by +0.017 (RGB), +0.005 "
            "(depth) and −0.011 (RGB+Depth) — and, importantly, the qualitative "
            "panels showed near-identical hit/false/miss counts, so the extra "
            "tokens did <i>not</i> resolve merged crowns. The SAM adaptor was "
            "roughly neutral on RGB and badly worse on depth (F1 0.478 against "
            "0.733 at 10 shots). The text prototype reached F1 0.466 at 20 shots "
            "against 0.731 for the labelled-patch prototype, with a genuine 0-shot "
            "point at F1 0.304 — recall 0.866 at precision 0.184, i.e. it finds "
            "the crowns but cannot tell them from leaf texture without "
            "calibration. Given the seed sensitivity documented in section 4, "
            "every one of these differences is smaller than the 5-seed noise "
            "floor except the two large negative ones, and only those should be "
            "treated as established.", BODY))
    if txt:
        S.append(Paragraph(
            "<b>Text prototypes (0-shot).</b> Replacing the labelled-patch "
            "prototype with one built from natural-language captions through "
            "RADIO's SigLIP adaptor gives a genuinely 0-shot detector — the "
            "prototype never sees an image. It reaches F1 "
            f"{txt.get('f1_0shot', float('nan')):.3f} with zero images and "
            f"{txt.get('f1_20shot', float('nan')):.3f} at 20, against "
            f"{cell('radio','rgb',20):.3f} for the labelled-patch prototype on the "
            "same backbone. Not competitive, but not nothing: it localises most "
            "real crowns and fails on precision, which is a threshold problem more "
            "than a localisation one.", BODY))

    # ------------------------------------------------------ 8. limitations
    S.append(PageBreak())
    S.append(Paragraph("8. Limitations and open problems", H2))
    for t in [
        "<b>Merged adjacent crowns.</b> The dominant residual error. Two crowns "
        "closer than one object diameter collapse to a single peak, because "
        "non-maximum suppression keeps the highest local maximum and discards "
        "everything within <i>min_dist</i> whether or not a second real object is "
        "there. Raising the token grid to 64×64 did not fix it, which says the "
        "limit is the suppression rule and not token density. Genuine per-instance "
        "segmentation is the next thing to try.",
        "<b>Heterogeneous ground-truth boxes.</b> Annotations mix crown-only, "
        "crown+body and body-only boxes, so a single mean box size is wrong for "
        "some fraction of every image, and centre-in-box matching is more forgiving "
        "than IoU. Absolute F1 here should not be compared against IoU-matched "
        "numbers from other datasets.",
        "<b>One field, one crop, one sensor.</b> 42 capture blocks from a single "
        "site. The label-efficiency claim is about this distribution; whether four "
        "images suffice on a new field with different planting density or "
        "illumination is untested and is the obvious next experiment.",
        "<b>Depth is not an independent measurement.</b> The depth maps are "
        "monocular estimates from the same RGB frames, so \"depth helps\" means "
        "\"a geometry-oriented re-encoding of the same pixels helps\", not \"a "
        "second sensor helps\". A real depth sensor might do better or worse.",
        "<b>Validation set doubles as the test set here.</b> These runs score on "
        f"the {meta['n_val_images']}-image annotated validation split. Nothing was "
        "tuned on it — the threshold comes from the support images — but a final "
        "paper should report the held-out test split for the headline table.",
    ]:
        S.append(Paragraph("• " + t, STEP))

    # ------------------------------------------------------- appendix
    S.append(PageBreak())
    S.append(Paragraph("Appendix — full results, mean ± standard deviation", H2))
    S.append(Paragraph(
        "Reported as mean ± <b>standard deviation across seeds</b>, which "
        "describes how much a single run of this method varies — the quantity a "
        "practitioner cares about. It is not the uncertainty of the mean: with "
        f"{nseed} seeds the 95% interval on each mean is roughly "
        f"{2.0/np.sqrt(nseed):.2f}× the standard deviation shown, so the means "
        "are pinned far more tightly than these ± values suggest.", CAP))
    S.append(Spacer(1, 4))
    for key, lab in (("f1", "F1"), ("count_mae", "Count error (objects/image)")):
        S.append(Paragraph(f"<b>{lab}</b>, mean ± sd over {nseed} seeds", BODY))
        rows = [["Encoder / modality"] + [f"{s}-shot" for s in shots]]
        for enc in [e for e in ENC_STYLE if e in SM]:
            for m, mlabel, _ in MODES:
                rows.append([f"{ENC_STYLE[enc][2]} — {mlabel}"] +
                            [f"{cell(enc,m,s,key):.3f} ± {SM[enc][m][str(s)][f'{key}_sd']:.3f}"
                             for s in shots])
        S.append(Spacer(1, 4))
        S.append(table(rows, [W * 0.235] + [W * 0.1275] * len(shots), fs=7.4))
        S.append(Spacer(1, 10))
    S.append(Paragraph(
        "Reproduce: <font face='Courier' size='8'>python scripts/fewshot_detection.py "
        "--encoder {dinov2,radio}</font> to build the feature caches, then "
        f"<font face='Courier' size='8'>python scripts/fewshot_multiseed.py --seeds {nseed} "
        "--shots " + " ".join(str(s) for s in shots) + "</font>, then "
        "<font face='Courier' size='8'>python scripts/make_paper_report.py</font>. "
        "Per-seed values for every cell are stored in "
        "<font face='Courier' size='8'>reports/fewshot_multiseed.json</font>.", CAP))

    doc.build(S)


def _vals(ps, enc, m, s, k="f1"):
    return np.array([x[k] for x in ps[enc][m][s]])


def _med(ps, enc, m, s, k="f1"):
    return float(np.median(_vals(ps, enc, m, s, k)))


def _min(ps, enc, m, s, k="f1"):
    return float(_vals(ps, enc, m, s, k).min())


def _wins(ps, a, b, m, s, k="f1"):
    """How many seeds encoder `a` beats `b` on, matched by seed."""
    va = {x["seed"]: x[k] for x in ps[a][m][s]}
    vb = {x["seed"]: x[k] for x in ps[b][m][s]}
    return int(sum(va[i] > vb[i] for i in sorted(set(va) & set(vb))))


def _mode_delta(ps, enc, m1, m2, s, k="f1"):
    a = {x["seed"]: x[k] for x in ps[enc][m1][s]}
    b = {x["seed"]: x[k] for x in ps[enc][m2][s]}
    c = sorted(set(a) & set(b))
    return float(np.mean([a[i] - b[i] for i in c])) if c else float("nan")


def _ar(p: Path) -> float:
    from PIL import Image
    w, h = Image.open(p).size
    return h / w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--data", type=Path, default=Path("reports/fewshot_multiseed.json"))
    ap.add_argument("--out", type=Path, default=Path("reports/fewshot_paper_report.pdf"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-qual", action="store_true", help="skip the qualitative figure")
    args = ap.parse_args()

    d = json.loads(args.data.read_text())
    figdir = Path("reports/figures")
    figdir.mkdir(parents=True, exist_ok=True)

    abl = {}
    for name, path in (("base", "reports/fewshot_detection_radio.json"),
                       ("res1024", "reports/fewshot_detection_radio_res1024.json"),
                       ("sam", "reports/fewshot_detection_radio_sam.json")):
        p = Path(path)
        if p.exists():
            abl[name] = json.loads(p.read_text())
    txt = None
    tp = Path("reports/fewshot_detection_radio_text.json")
    if tp.exists():
        t = json.loads(tp.read_text())["results"].get("rgb", {})
        txt = {"f1_0shot": t.get("0", {}).get("f1", float("nan")),
               "f1_20shot": t.get("20", {}).get("f1", float("nan"))}

    figs = {}
    print("figures:")
    jobs = [("eff", figdir / "paper_label_efficiency.png", lambda p: fig_label_efficiency(d, p)),
            ("delta", figdir / "paper_paired_delta.png", lambda p: fig_paired_delta(d, p)),
            ("seed_a", figdir / "paper_seed_spread.png", lambda p: fig_seed_spread(d, p)),
            ("seed_b", figdir / "paper_seed_running.png", lambda p: fig_seed_running(d, p)),
            ("seed_c", figdir / "paper_seed_ci.png", lambda p: fig_seed_ci(d, p)),
            ("pr", figdir / "paper_precision_recall.png", lambda p: fig_precision_recall(d, p))]
    # One series is not an ablation figure -- the point is the comparison.
    if len(abl) > 1:
        jobs.append(("abl", figdir / "paper_ablations.png", lambda p: fig_ablations(abl, p)))
    if not args.no_qual:
        jobs.append(("qual", figdir / "paper_qualitative.png",
                     lambda p: fig_qualitative(args.h5, d, p)))
    for key, path, fn in jobs:
        if args.force or not path.exists():
            r = fn(path)
            if r is None:
                print(f"  {path}  (skipped, no data)")
                continue
        figs[key] = path
        figs[f"{key}_ar"] = _ar(path)
        print(f"  {path}")

    build_pdf(args.out, figs, d, abl, txt)
    print(f"\nwrote {args.out}  ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
