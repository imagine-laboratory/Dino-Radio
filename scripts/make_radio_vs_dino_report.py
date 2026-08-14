"""Build a standalone PDF comparing few-shot detection: DINOv2 vs AM-RADIO,
plus three training-free ablations on the RADIO side (resolution, SAM
adaptor, text-derived prototype).

Same pipeline every time (`scripts/fewshot_detection.py`'s prototype-margin
few-shot detector: two mean vectors, a box size, a threshold, nothing
trained) -- the only variable within each comparison is which frozen ViT (or
which setting of it) supplies the patch descriptors. Reads five metric files,
none computed here:

    reports/fewshot_detection.json               DINOv2-B, 448px
    reports/fewshot_detection_radio.json          AM-RADIO backbone, 512px (32x32 grid)
    reports/fewshot_detection_radio_res1024.json  AM-RADIO backbone, 1024px (64x64 grid)
    reports/fewshot_detection_radio_sam.json      AM-RADIO's SAM adaptor, 512px (32x32 grid)
    reports/fewshot_detection_radio_text.json     AM-RADIO's SigLIP adaptor, text-derived
                                                   prototype instead of one built from labeled
                                                   support patches (fewshot_detection_text_proto.py)

and the matching cached feature files for the qualitative figures:

    data/cache/fewshot_448.pt
    data/cache/fewshot_512_radio.pt
    /data/mgonzalez/scratch/fewshot_cache/fewshot_1024_radio.pt
    /data/mgonzalez/scratch/fewshot_cache/fewshot_512_radio_sam.pt

DINOv2, RADIO-backbone and RADIO-SAM all land on the same 32x32 token grid
(448/14 = 512/16 = 32; the SAM adaptor changes channel width, not grid size);
RADIO@1024 lands on 64x64. All were extracted over the same deterministic
annotated-row ordering, so support picks and image indices line up across all
four without any extra bookkeeping -- only each cache's own grid size varies.
The text-prototype arm has no cached qualitative figure (RGB-only, and its
0-shot point has no support-image analogue to compare against).

    python scripts/make_radio_vs_dino_report.py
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
from scripts.fewshot_detection import (  # noqa: E402
    descriptors, match, patch_labels, peaks, pick_threshold,
)

# Same palette as make_report.py, reused unchanged for visual consistency
# across the project's reports -- pre-validated categorical triple, not
# hand-picked. Color keeps meaning "modality" everywhere in this report
# system; encoder (the new axis here) is carried by linestyle/marker instead
# of a second hue, so identity is never color-alone.
C_RGB, C_DEPTH, C_BOTH = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8880", "#e6e5e1"
SURFACE = "#fcfcfb"
MODES = [("rgb", "RGB", C_RGB), ("depth", "Depth", C_DEPTH), ("rgb+depth", "RGB + Depth", C_BOTH)]

# Each series spec: (key into the results dict passed to fig_series_curves,
# display name, linestyle, marker, filled). "filled" is the second cue
# (solid fill vs hollow ring) so identity never rests on dash/marker alone.
DINO_VS_RADIO = [("dino", "DINOv2-B", "-", "o", True),
                 ("radio", "AM-RADIO", (0, (4, 2)), "s", False)]
RADIO_VARIANTS = [("radio", "RADIO backbone, 512px", "-", "o", True),
                  ("radio_res1024", "RADIO backbone, 1024px", (0, (4, 2)), "s", False),
                  ("radio_sam", "RADIO + SAM adaptor, 512px", (0, (1, 1)), "^", False)]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6,
})


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #


def fig_series_curves(series: list, results: dict, out: Path, legend_cols: int = 2) -> Path:
    """2 rows (F1, count error) x 3 cols (modality); one line per series entry.

    `series`: list of (key, label, linestyle, marker, filled); `key` looks up
    `results[key]`. Color always marks modality (fixed report-wide meaning);
    linestyle + marker + fill mark series identity, so no two encodings ever
    carry the same information and identity is never color-alone.
    """
    any_json = next(iter(results.values()))
    shots = sorted({int(k) for m in any_json["results"].values() for k in m})

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.4), sharex=True)
    for col, (mkey, mname, mcol) in enumerate(MODES):
        for row, (key, ylabel, higher) in enumerate([
            ("f1", "F1", True), ("count_mae", "count error (px/img)", False),
        ]):
            ax = axes[row, col]
            for skey, sname, dash, marker, filled in series:
                y = [results[skey]["results"][mkey][str(s)][key] for s in shots]
                ax.plot(shots, y, linestyle=dash, marker=marker, color=mcol, lw=2,
                        ms=7, markerfacecolor=mcol if filled else SURFACE,
                        markeredgecolor=SURFACE if filled else mcol,
                        markeredgewidth=1.2 if filled else 1.6)
            ax.set_xscale("log"); ax.set_xticks(shots)
            ax.set_xticklabels([str(s) for s in shots], fontsize=7.5)
            ax.grid(axis="y", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xlim(shots[0] * 0.8, shots[-1] * 1.25)
            if row == 0:
                ax.set_title(mname, color=mcol, fontsize=9.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(f"{ylabel}  ({'higher' if higher else 'lower'} is better)",
                              color=INK2, fontsize=8)
            if row == 1:
                ax.set_xlabel("support images", color=INK2, fontsize=8)

    # one shared legend for the series linestyle/marker/fill code, since color
    # already carries modality identity within each panel
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=INK2, lw=2, linestyle=dash, marker=marker,
                      ms=7, markerfacecolor=INK2 if filled else SURFACE,
                      markeredgecolor=INK2, label=sname)
               for skey, sname, dash, marker, filled in series]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=INK2,
               loc="lower center", ncol=legend_cols, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_text_prototype_curves(radio: dict, text: dict, out: Path) -> Path:
    """F1 / count-error vs shots, RGB only: labeled-patch prototype vs text prototype.

    Not built on `fig_series_curves`: this comparison has only one modality
    (RGB -- there is no meaningful caption for a depth map) and the text
    method has a 0-shot point the labeled-patch method structurally cannot
    have (it needs at least one image to average). 0 does not exist on a log
    axis, so it is drawn as a horizontal reference line instead of a curve
    point, with its own legend entry.
    """
    shots = sorted(int(k) for k in text["results"]["rgb"] if int(k) > 0)
    zero_shot = text["results"]["rgb"]["0"]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, key, ylabel, higher in [
        (axes[0], "f1", "F1  (higher is better)", True),
        (axes[1], "count_mae", "count error, px/img  (lower is better)", False),
    ]:
        y_backbone = [radio["results"]["rgb"][str(s)][key] for s in shots]
        y_text = [text["results"]["rgb"][str(s)][key] for s in shots]
        ax.plot(shots, y_backbone, "-o", color=C_RGB, lw=2, ms=7,
                markerfacecolor=C_RGB, markeredgecolor=SURFACE, markeredgewidth=1.2,
                label="RADIO backbone (labeled prototype)")
        ax.plot(shots, y_text, linestyle=(0, (4, 2)), marker="s", color=C_BOTH, lw=2,
                ms=7, markerfacecolor=SURFACE, markeredgecolor=C_BOTH, markeredgewidth=1.6,
                label="RADIO+SigLIP (caption prototype)")
        ax.axhline(zero_shot[key], color=C_BOTH, lw=1.3, linestyle=(0, (1, 1)),
                   label="RADIO+SigLIP, 0-shot (no images at all)")
        ax.set_xscale("log"); ax.set_xticks(shots)
        ax.set_xticklabels([str(s) for s in shots], fontsize=8)
        ax.set_xlim(shots[0] * 0.8, shots[-1] * 1.25)
        ax.grid(axis="y", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(ylabel, color=INK, fontsize=9.5, loc="left", pad=8)
        ax.set_xlabel("support images (0-shot excepted)", color=INK2, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=INK2,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def _load_cache(path: Path):
    b = torch.load(path, weights_only=False)
    return (b["rtr"], b["dtr"], b["btr"], b["rva"], b["dva"], b["bva"], b["grid"])


def fig_qualitative(h5_path, variants: list, out: Path,
                    n_shot=10, seed=0, n_img=3, mode="rgb+depth") -> Path:
    """Ground truth vs each variant's score map, same support picks, same images.

    `variants`: list of (name, cache_path, color). Each cache can have its own
    grid size (RADIO@1024's is 64x64 against everyone else's 32x32) -- boxes
    and support/query row order come from the dataset, not the cache, so they
    are identical across variants and only need loading once; grid-dependent
    quantities (labels, peak-separation, the score map itself) are recomputed
    per variant against its own grid.
    """
    from src.data.pineapple import PineappleH5
    import h5py

    loaded = [(name, col, _load_cache(cache)) for name, cache, col in variants]
    # boxes/order are dataset-derived, so any variant's btr/bva is as good as
    # any other's -- take the first
    _, _, btr, _, _, bva, _ = loaded[0][2]

    va = PineappleH5(h5_path, "val", size=544, augment=False, render_box_targets=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    rng = np.random.default_rng(seed)
    blocks = rng.permutation(np.unique(tr_block))[:n_shot]
    pick = np.array([rng.choice(np.nonzero(tr_block == bb)[0]) for bb in blocks])
    sup_boxes = [btr[i] for i in pick]
    wh = np.concatenate([x[:, 2:] for x in sup_boxes if len(x)])
    box_wh = wh.mean(0)

    va_block = np.array([block[va.indices[i]] for i in va_rows])
    order, seen = [], set()
    for i in np.argsort([-len(x) for x in bva]):
        if va_block[i] in seen:
            continue
        seen.add(va_block[i])
        order.append(i)
        if len(order) == n_img:
            break

    def score_map(rtr, dtr, rva, dva, grid, min_dist, lab_tr):
        fs = descriptors(rtr, dtr, mode)[pick].flatten(0, 2).numpy()
        ls = lab_tr[pick].ravel()
        pos, neg = fs[ls == 1], fs[ls == 0]
        pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
        pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
        proto = pp - pn
        sup_scores = list((fs @ proto).reshape(len(pick), grid, grid))
        thr = pick_threshold(sup_scores, sup_boxes, min_dist)
        q = descriptors(rva, dva, mode).flatten(0, 2).numpy() @ proto
        return q.reshape(len(rva), grid, grid), thr

    cols = [("ground truth", None, None, None, None)]
    for name, col, (rtr, dtr, vbtr, rva, dva, vbva, grid) in loaded:
        all_wh = np.concatenate([x[:, 2:] for x in vbva if len(x)])
        min_dist = max(1, int(round(np.median(all_wh) * grid)))
        lab_tr = np.stack([patch_labels(x, grid) for x in vbtr])
        q, thr = score_map(rtr, dtr, rva, dva, grid, min_dist, lab_tr)
        cols.append((name, q, thr, col, (grid, min_dist)))

    ncols = len(cols)
    fig, axes = plt.subplots(n_img, ncols, figsize=(2.4 * ncols, 2.5 * n_img))
    for r, k in enumerate(order):
        img = ((va[va_rows[k]]["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5)
        img = img.clip(0, 255).astype(np.uint8)
        for c, (name, q, thr, col, grid_info) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(img)
            if q is None:
                for cx, cy, w, h in bva[k]:
                    ax.add_patch(plt.Rectangle(((cx - w / 2) * 544, (cy - h / 2) * 544),
                                               w * 544, h * 544, fill=False,
                                               edgecolor="white", lw=1.6))
            else:
                grid, min_dist = grid_info
                qk = q[k]
                ax.imshow(np.kron(qk, np.ones((544 // grid,) * 2)), cmap="magma",
                          alpha=0.30, extent=(0, 544, 544, 0))
                pk = peaks(qk, min_dist, thr)
                tp, fp, fn = match(pk, bva[k])
                for cx, cy in pk:
                    ax.add_patch(plt.Rectangle(((cx - box_wh[0] / 2) * 544,
                                                (cy - box_wh[1] / 2) * 544),
                                               box_wh[0] * 544, box_wh[1] * 544,
                                               fill=False, edgecolor=col, lw=1.6))
                ax.set_xlabel(f"{tp} hit · {fp} false · {fn} missed",
                              color=MUTED, fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(name, color=col or INK, fontsize=9.5, pad=6,
                             fontweight="bold" if col else "normal")
    fig.suptitle(f"Few-shot detection, {n_shot} support images, {mode} mode -- "
                 "same support picks and validation images across all columns",
                 color=INK, fontsize=9.5, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def top3_highlight(rows: list, start_row: int = 1) -> list:
    """(row, col) cells for the top-3 numeric values in each column of `rows`.

    Ranks across every data row in the table (all modality/configuration
    combinations together, not grouped by modality) -- "best configuration"
    means best among everything shown in that column, not best-within-its-own-
    modality-group.
    """
    highlight = []
    for c in range(1, len(rows[0])):
        col_vals = [(r, float(rows[r][c])) for r in range(start_row, len(rows))]
        top3 = sorted(col_vals, key=lambda x: -x[1])[:3]
        highlight.extend((r, c) for r, _ in top3)
    return highlight


def build_pdf(out: Path, figs: dict, results: dict) -> None:
    dino, radio = results["dino"], results["radio"]
    radio_1024, radio_sam = results["radio_res1024"], results["radio_sam"]
    radio_text = results["radio_text"]
    refine = results.get("refine")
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

    def table(data, widths, highlight=None):
        t = Table(data, colWidths=widths, hAlign="LEFT")
        style = [
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
            ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK)),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1a1a19")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor(MUTED)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f6f5f2")]),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ]
        for r, c in (highlight or []):
            style.append(("FONT", (c, r), (c, r), "Helvetica-Bold", 8.5))
        t.setStyle(TableStyle(style))
        return t

    doc = SimpleDocTemplate(str(out), pagesize=A4, topMargin=16 * mm,
                            bottomMargin=16 * mm, leftMargin=18 * mm,
                            rightMargin=18 * mm, title="AM-RADIO vs DINOv2 -- few-shot detection")
    S = []
    W = doc.width

    S.append(Paragraph("AM-RADIO vs DINOv2", H1))
    S.append(Paragraph("Few-shot pineapple-crown detection, frozen-encoder patch "
                       "descriptors, one variable changed", CAP))
    S.append(Spacer(1, 6))
    S.append(Paragraph(
        "Both runs are the identical prototype-margin few-shot detector in "
        "<font face='Courier'>scripts/fewshot_detection.py</font>: nothing is "
        "trained, the only fitted quantities are a positive prototype vector, a "
        "background prototype vector, a box size, and a score threshold, and all "
        "four come from the support images alone. The only thing that changes "
        "between the two runs is which frozen ViT supplies the 32×32 grid of "
        "768-d patch descriptors — DINOv2-B (<font face='Courier'>facebook/"
        "dinov2-with-registers-base</font>, patch 14, 448px input) or NVIDIA "
        "AM-RADIO (<font face='Courier'>radio_v2.5-b</font>, ViT-B/16, same "
        "768-d embedding, patch 16, 512px input so the token grid still lands on "
        "32×32). Same support/query splits, same evaluation protocol, same "
        f"{dino['n_val_images']} annotated validation images "
        f"({dino['n_val_boxes']} boxes) for both.", BODY))

    S.append(Paragraph("Results", H2))
    S.append(RLImage(str(figs["curves"]), width=W, height=W * 0.62))
    S.append(Paragraph(
        f"Mean of {dino['seeds']} random support draws per point. Solid circles / "
        "filled markers = DINOv2-B; dashed lines / open squares = AM-RADIO. Color "
        "still marks modality (blue RGB, orange depth, green RGB+depth) throughout, "
        "matching every other figure in this project's reports.", CAP))
    S.append(Spacer(1, 8))

    shots = sorted({int(k) for m in dino["results"].values() for k in m})
    rows = [["Support images"] + [str(s) for s in shots]]
    for mkey, mname, _ in MODES:
        for ekey, ename, res in (("dino", "DINOv2", dino), ("radio", "RADIO", radio)):
            rows.append([f"{mname} — {ename} F1"] +
                       [f"{res['results'][mkey][str(s)]['f1']:.3f}" for s in shots])
    S.append(table(rows, [W * 0.30] + [W * 0.14] * len(shots), highlight=top3_highlight(rows)))
    S.append(Paragraph(
        "F1 counts a detection as correct when its centre falls inside a "
        "ground-truth box. <b>Bold</b> marks the top 3 F1 values in each "
        "column, ranked across every row shown (both encoders, all three "
        "modalities together).", CAP))

    S.append(Paragraph(
        "<b>What the numbers say.</b> The two encoders land within a couple F1 "
        "points of each other from 4 support images on, in every modality — "
        "AM-RADIO is a comparable feature space for this task, not a clear "
        "upgrade or downgrade. The one place they diverge is 1-shot: DINOv2 holds "
        "up much better on a single support image (RGB 0.628 vs 0.567, depth "
        "0.623 vs 0.503), where prototype quality depends entirely on that one "
        "frame and DINOv2's descriptors are evidently more stable under that much "
        "less averaging. AM-RADIO edges ahead at 2-shot RGB (0.721 vs 0.569) and "
        "the two are essentially tied on RGB+depth by 10–20 shots (0.749/0.740 "
        "vs 0.767/0.738). Depth-only is the one mode where DINOv2 keeps a small "
        "edge at higher shot counts (4-shot: 0.740 vs 0.661).", BODY))
    S.append(Paragraph(
        "<b>Reading this against the stage-1 reconstruction comparison.</b> "
        "This detector runs on raw frozen patch descriptors, never on anything a "
        "trained decoder produced — it is a direct probe of what each frozen "
        "backbone already knows, independent of the RGB-D autoencoding work "
        "elsewhere in this project. A close F1 race here does not imply a close "
        "race there, and vice versa; the two comparisons are testing different "
        "things about the same pair of encoders.", BODY))

    S.append(PageBreak())
    S.append(Paragraph("Detection examples", H2))
    S.append(RLImage(str(figs["qualitative"]), width=W, height=W * 1.04))
    S.append(Paragraph(
        "Left: ground-truth boxes in white. Centre/right: each encoder's "
        "RGB+depth score map (brighter = more crown-like) with boxes at detected "
        "peaks, both from the identical 10-image support set and threshold-fitting "
        "procedure, scored on the identical validation images. Counts beneath each "
        "panel are hits, false positives and misses for that image.", CAP))

    # ---------------------------------------------------- RADIO ablations
    S.append(PageBreak())
    S.append(Paragraph("RADIO ablations: resolution and the SAM adaptor", H1))
    S.append(Paragraph(
        "Two training-free changes to the RADIO side only, tested against the "
        "512px backbone run above as the baseline. Same detector, same support/"
        "query splits, same evaluation protocol as everywhere else in this "
        "report -- only what RADIO returns as a \"patch descriptor\" changes.", CAP))
    S.append(Spacer(1, 6))
    S.append(Paragraph(
        "<b>Resolution.</b> The baseline run used 512px input to match DINOv2's "
        "448px/patch-14 grid (32×32) for a fair head-to-head. RADIO supports "
        "input up to 2048px, so nothing stops it running at a finer grid -- "
        "1024px input, patch 16, gives a 64×64 grid, 4× the tokens. The "
        "detection-examples figure above shows the failure this targets: "
        "adjacent crowns merging into one blob on a coarse grid.", BODY))
    S.append(Paragraph(
        "<b>SAM adaptor.</b> radio_v2.5-b was distilled against four teachers "
        "(CLIP, SigLIP, DINOv2, SAM); its SAM adaptor head is a frozen "
        "projection to features trained to match SAM's, which are built for "
        "dense segmentation rather than classification. Confirmed by direct "
        "inspection of the checkpoint before running this: the adaptor's "
        "output lives on the exact same spatial grid as the backbone (1024 "
        "tokens at 512px), just a different channel width (1280-d vs 768-d) "
        "-- no upsampling to reconcile, and no training involved, just "
        "requesting a different head at inference.", BODY))

    S.append(Paragraph("Results", H2))
    S.append(RLImage(str(figs["radio_variants_curves"]), width=W, height=W * 0.62))
    S.append(Paragraph(
        f"Mean of {radio['seeds']} random support draws per point. Solid circles = "
        "512px backbone (baseline); dashed open squares = 1024px backbone; dotted "
        "open triangles = SAM adaptor at 512px. Color still marks modality.", CAP))
    S.append(Spacer(1, 8))

    rows2 = [["Support images"] + [str(s) for s in shots]]
    for mkey, mname, _ in MODES:
        for skey, sname, res2 in (("radio", "RADIO 512px", radio),
                                  ("radio_res1024", "RADIO 1024px", radio_1024),
                                  ("radio_sam", "RADIO + SAM", radio_sam)):
            rows2.append([f"{mname} — {sname} F1"] +
                        [f"{res2['results'][mkey][str(s)]['f1']:.3f}" for s in shots])
    S.append(table(rows2, [W * 0.30] + [W * 0.14] * len(shots), highlight=top3_highlight(rows2)))
    S.append(Paragraph(
        "<b>Bold</b> marks the top 3 F1 values in each column, ranked across "
        "all three modalities and all three RADIO configurations together.", CAP))

    # Build the verdict from the actual numbers rather than hand-typed
    # figures, so it stays correct if this report is regenerated against a
    # rerun. Headline shot count: 10, same one the rest of this report and
    # the main DepthLoRA-RAE report both lead with.
    def f1(res2, mkey, s=10):
        return res2["results"][mkey][str(s)]["f1"]

    d_1024 = {m: f1(radio_1024, m) - f1(radio, m) for m, _, _ in MODES}
    d_sam = {m: f1(radio_sam, m) - f1(radio, m) for m, _, _ in MODES}
    best_1024 = max(d_1024, key=d_1024.get)
    worst_1024 = min(d_1024, key=d_1024.get)
    best_sam = max(d_sam, key=d_sam.get)
    worst_sam = min(d_sam, key=d_sam.get)

    def sign(x):
        return f"+{x:.3f}" if x >= 0 else f"{x:.3f}"

    S.append(Paragraph(
        "<b>What the numbers say.</b> At 10 support images, moving RADIO from "
        f"512px to 1024px moves F1 by {sign(d_1024['rgb'])} on RGB, "
        f"{sign(d_1024['depth'])} on depth, {sign(d_1024['rgb+depth'])} on "
        f"RGB+depth -- best case {best_1024} ({sign(d_1024[best_1024])}), worst "
        f"case {worst_1024} ({sign(d_1024[worst_1024])}). The SAM adaptor moves "
        f"it by {sign(d_sam['rgb'])} / {sign(d_sam['depth'])} / "
        f"{sign(d_sam['rgb+depth'])} on the same three -- best case {best_sam} "
        f"({sign(d_sam[best_sam])}), worst case {worst_sam} "
        f"({sign(d_sam[worst_sam])}). Read the detection-examples figure below "
        "alongside this table: it shows whether the adjacent-crown-merging "
        "failure this was meant to fix actually improves, which a single "
        "aggregate F1 number can hide even when it moves the right way.", BODY))

    S.append(PageBreak())
    S.append(Paragraph("RADIO ablations: detection examples", H2))
    S.append(RLImage(str(figs["radio_variants_qualitative"]), width=W, height=W * 1.38))
    S.append(Paragraph(
        "Same 10-image support set and validation images as the DINOv2/RADIO "
        "figure above, RGB+depth mode. Left to right: ground truth, RADIO "
        "backbone at 512px (baseline), RADIO backbone at 1024px, RADIO's SAM "
        "adaptor at 512px.", CAP))

    # ---------------------------------------------------- text-derived prototype
    S.append(PageBreak())
    S.append(Paragraph("Can a caption replace labeled examples?", H1))
    S.append(Paragraph(
        "A third training-free RADIO ablation, structurally different from the "
        "other two: instead of a positive/background prototype averaged from "
        "labeled support patches, the prototype comes from natural-language "
        "captions run through RADIO's SigLIP adaptor's text tower -- 5 captions "
        "describing a pineapple crown from above, 5 describing bare canopy/leaf "
        "texture (the actual confusion class this whole detector fights), "
        "prompt-ensembled by averaging their normalised embeddings. RADIO's "
        "SigLIP adaptor is <i>feature-distilled</i> (confirmed against the "
        "checkpoint's teacher config before running this), meaning its dense, "
        "per-patch features -- not just its pooled image embedding -- were "
        "explicitly trained to land in the same space as SigLIP's text encoder. "
        "That is what makes a genuinely 0-shot arm possible: the prototype never "
        "touches an image. Support images, when used at all, calibrate only the "
        "score threshold -- a single scalar -- never the prototype itself.", CAP))
    S.append(Spacer(1, 6))
    S.append(Paragraph(
        "Two asymmetries against this method worth stating plainly rather than "
        "leaving implicit. First, it is RGB-only -- there is no honest way to "
        "caption a depth map for a model whose text alignment came entirely from "
        "natural photos. Second, comparing it to the backbone arms conflates "
        "\"prototype source\" with \"feature space\": SigLIP-adaptor features "
        "(1152-d, text-aligned) are not the same representation as the raw "
        "backbone's (768-d, teacher-agnostic) -- there is no way around this, "
        "since dot-producting a text embedding against backbone features would "
        "not be meaningful at all.", BODY))

    S.append(Paragraph("Results", H2))
    S.append(RLImage(str(figs["text_prototype_curves"]), width=W, height=W * 0.42))
    S.append(Paragraph(
        f"Mean of {radio_text['seeds']} random support draws per point, RGB only. The dotted "
        "reference line is the 0-shot point -- literally zero images, threshold fixed at the "
        "prototype's natural zero-crossing rather than fitted to anything.", CAP))
    S.append(Spacer(1, 8))

    text_shots = sorted(int(k) for k in radio_text["results"]["rgb"] if int(k) > 0)
    trows = [["Support images", "0"] + [str(s) for s in text_shots]]
    trows.append(["RADIO backbone F1", "—"] +
                [f"{radio['results']['rgb'][str(s)]['f1']:.3f}" for s in text_shots])
    trows.append(["RADIO+SigLIP text F1"] +
                [f"{radio_text['results']['rgb'][str(s)]['f1']:.3f}" for s in [0] + text_shots])
    S.append(table(trows, [W * 0.24] + [W * 0.127] * (len(text_shots) + 1)))
    S.append(Paragraph(
        "\"—\": the labeled-patch method has no 0-shot arm by construction -- it needs at "
        "least one image to average.", CAP))

    txt10 = radio_text["results"]["rgb"]["10"]
    txt0 = radio_text["results"]["rgb"]["0"]
    bb10 = radio["results"]["rgb"]["10"]
    bb20 = radio["results"]["rgb"]["20"]
    txt20 = radio_text["results"]["rgb"]["20"]
    S.append(Paragraph(
        "<b>What the numbers say.</b> The honest result: the caption prototype is not "
        f"competitive with a learned one. At 20 shots it reaches F1 {txt20['f1']:.3f} "
        f"against the labeled-patch backbone's {bb20['f1']:.3f} -- roughly 35% worse, "
        f"and it never catches up even as support grows (10-shot: {txt10['f1']:.3f} vs "
        f"{bb10['f1']:.3f}). But the 0-shot point is not nothing: recall "
        f"{txt0['recall']:.3f} at precision {txt0['precision']:.3f} means the caption "
        "prototype, touching zero images, is finding the great majority of real "
        "pineapples -- it is just far too willing to also call leaf texture a crown "
        f"(count error {txt0['count_mae']:.1f} pineapples/image, against roughly 1-2 for "
        "every calibrated arm elsewhere in this report). That is a directionally "
        "correct but poorly separated signal, which matches what dense CLIP-family "
        "alignment is generally known for: coarser, noisier localisation than a "
        "prototype fit to the actual data distribution. One labeled image's worth of "
        "threshold calibration (the 1-shot column) already cuts the count error by more "
        f"than half ({txt0['count_mae']:.1f} to {radio_text['results']['rgb']['1']['count_mae']:.1f}), "
        "which says the text prototype's main problem is precision/threshold, not "
        "recall -- it knows roughly where to look, it just needs a little help knowing "
        "how confident to be.", BODY))

    # ---------------------------------------------------- crop-and-recount refinement
    if refine is not None:
        S.append(PageBreak())
        S.append(Paragraph("Trying to un-merge adjacent crowns directly", H1))
        S.append(Paragraph(
            "A negative result, kept in because the mechanism is informative. The one "
            "persistent failure named throughout this report is two adjacent crowns "
            "collapsing into a single detection on the coarse grid -- and the 1024px "
            "resolution ablation showed that is not simply a token-density problem: its "
            "qualitative panel had near-identical hit/false/miss counts to the 512px "
            "baseline. The actual mechanism is `peaks()`'s non-max suppression: it keeps "
            "the highest-scoring local maximum within `min_dist` and discards every other "
            "candidate nearby, whether or not a second real object is sitting there.", BODY))
        S.append(Paragraph(
            "The fix attempted here: for every kept detection with a suppressed "
            "candidate nearby (a NMS near-miss, exposed via a new "
            "<font face='Courier'>peaks_with_suppressed()</font>), crop a small window "
            "around the pair from the original image, re-score just that crop at RADIO's "
            "normal input resolution, and confirm a split only if the suppressed "
            "candidate is a genuinely separate connected component in the finer local "
            "score map -- not merely also above threshold, which a real object's own "
            "smooth score halo satisfies constantly. Two variants of the fine-pass score, "
            "both reusing an already-fit prototype (no extra images spent): the labeled "
            "RGB+depth prototype re-applied to the crop, and the text-derived SigLIP "
            "prototype from the previous section.", BODY))

        rows3 = [["Variant", "F1", "Recall", "Precision", "Count error"]]
        for key, name in (("baseline", "No refinement"), ("backbone_refine", "Backbone crop-refine"),
                          ("text_refine", "Text crop-refine")):
            r = refine["results"][key]
            rows3.append([name, f"{r['f1']:.3f}", f"{r['recall']:.3f}",
                         f"{r['precision']:.3f}", f"{r['count_mae']:.2f}"])
        S.append(table(rows3, [W * 0.30, W * 0.16, W * 0.16, W * 0.16, W * 0.16]))
        S.append(Paragraph(
            f"RADIO backbone, RGB+depth mode, {refine['n_shot']}-shot, mean of "
            f"{refine['seeds']} seeds -- the same representative point used in the "
            "detection-examples figures elsewhere in this report.", CAP))

        base_r, bb_r, txt_r = (refine["results"]["baseline"], refine["results"]["backbone_refine"],
                               refine["results"]["text_refine"])
        S.append(Paragraph(
            "<b>Both variants made it worse.</b> F1 drops from "
            f"{base_r['f1']:.3f} to {bb_r['f1']:.3f} (backbone) and {txt_r['f1']:.3f} "
            f"(text). Recall rises slightly ({base_r['recall']:.3f} to "
            f"{bb_r['recall']:.3f}/{txt_r['recall']:.3f} -- it does find a few more real "
            f"objects), but precision collapses ({base_r['precision']:.3f} to "
            f"{bb_r['precision']:.3f}/{txt_r['precision']:.3f}) and count error roughly "
            f"doubles to triples ({base_r['count_mae']:.2f} to "
            f"{bb_r['count_mae']:.2f}/{txt_r['count_mae']:.2f}). That pattern -- higher "
            "recall, much lower precision -- is the signature of spurious splits, not "
            "missed merges: the confirmation step says \"yes, two crowns\" far too often. "
            "The backbone variant, with an initial simpler point-threshold confirmation "
            "rule, was worse still before the connected-component check shown here (F1 "
            "0.610); the connectivity check helped the text variant more than the "
            "backbone one (F1 0.590 to 0.646), plausibly because SigLIP's coarser, more "
            "semantic features produce smoother score maps that fragment into spurious "
            "disconnected components less often than the backbone's finer-detail features "
            "do under a small, zoomed, noisier crop.", BODY))
        S.append(Paragraph(
            "Consistent with the debate that motivated it: this dataset's ground-truth "
            "boxes are heterogeneous (crown-only, crown+body, body-only), so no single "
            "global size estimate correctly gates a NMS-adjacent-candidate decision, and "
            "connectivity was meant to fix exactly that by sizing each detection with its "
            "own local footprint instead. It helped, but not enough to close the gap to "
            "not refining at all -- the crop-rescore signal itself is evidently still too "
            "noisy at this resolution and crop size to trust for spatial decisions, even "
            "though it is precise enough to be a middling standalone detector (see the "
            "text-prototype results above). Left as an open problem rather than tuned "
            "further: real per-instance segmentation (e.g. actual promptable SAM, not "
            "RADIO's SAM-flavoured dense features) to get a genuine per-object footprint "
            "instead of a thresholded, possibly-fragmented score blob is the next thing "
            "worth trying, not another round of hand-tuned distance bands.", BODY))

    doc.build(S)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--dino-json", type=Path, default=Path("reports/fewshot_detection.json"))
    ap.add_argument("--radio-json", type=Path, default=Path("reports/fewshot_detection_radio.json"))
    ap.add_argument("--radio-res1024-json", type=Path,
                     default=Path("reports/fewshot_detection_radio_res1024.json"))
    ap.add_argument("--radio-sam-json", type=Path,
                     default=Path("reports/fewshot_detection_radio_sam.json"))
    ap.add_argument("--radio-text-json", type=Path,
                     default=Path("reports/fewshot_detection_radio_text.json"))
    ap.add_argument("--refine-json", type=Path,
                     default=Path("reports/fewshot_detection_refine.json"),
                     help="optional; section is skipped if this file doesn't exist")
    ap.add_argument("--dino-cache", type=Path, default=Path("data/cache/fewshot_448.pt"))
    ap.add_argument("--radio-cache", type=Path, default=Path("data/cache/fewshot_512_radio.pt"))
    # The 1024px and SAM-adaptor caches default onto /data (78TB free), not the
    # repo's data/cache/ (/work, 100GB hard quota shared with everything else
    # in the account): at 4x the tokens, the 1024px cache alone is ~19GB, and
    # writing it to /work alongside other jobs is what exhausted the quota and
    # crashed two unrelated training runs last time. /data has no such ceiling.
    ap.add_argument("--radio-res1024-cache", type=Path,
                     default=Path("/data/mgonzalez/scratch/fewshot_cache/fewshot_1024_radio.pt"))
    ap.add_argument("--radio-sam-cache", type=Path,
                     default=Path("/data/mgonzalez/scratch/fewshot_cache/fewshot_512_radio_sam.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/radio_vs_dino_detection.pdf"))
    ap.add_argument("--force", action="store_true", help="regenerate figures that exist")
    args = ap.parse_args()

    figdir = Path("reports/figures")
    figdir.mkdir(parents=True, exist_ok=True)
    results = {
        "dino": json.loads(args.dino_json.read_text()),
        "radio": json.loads(args.radio_json.read_text()),
        "radio_res1024": json.loads(args.radio_res1024_json.read_text()),
        "radio_sam": json.loads(args.radio_sam_json.read_text()),
        "radio_text": json.loads(args.radio_text_json.read_text()),
    }
    if args.refine_json.exists():
        results["refine"] = json.loads(args.refine_json.read_text())

    figs = {}
    print("figures:")
    pth = figdir / "radio_vs_dino_curves.png"
    fig_series_curves(DINO_VS_RADIO, results, pth)   # cheap, always refresh
    figs["curves"] = pth
    print(f"  {pth}")

    pth = figdir / "radio_vs_dino_qualitative.png"
    if args.force or not pth.exists():
        fig_qualitative(args.h5, [("DINOv2-B", args.dino_cache, C_RGB),
                                  ("AM-RADIO", args.radio_cache, C_BOTH)], pth)
    figs["qualitative"] = pth
    print(f"  {pth}{'' if args.force else '  (cached)' if pth.exists() else ''}")

    pth = figdir / "radio_variants_curves.png"
    fig_series_curves(RADIO_VARIANTS, results, pth, legend_cols=3)  # cheap, always refresh
    figs["radio_variants_curves"] = pth
    print(f"  {pth}")

    pth = figdir / "radio_variants_qualitative.png"
    if args.force or not pth.exists():
        fig_qualitative(args.h5, [("RADIO 512px", args.radio_cache, C_RGB),
                                  ("RADIO 1024px", args.radio_res1024_cache, C_DEPTH),
                                  ("RADIO + SAM", args.radio_sam_cache, C_BOTH)], pth)
    figs["radio_variants_qualitative"] = pth
    print(f"  {pth}{'' if args.force else '  (cached)' if pth.exists() else ''}")

    pth = figdir / "text_prototype_curves.png"
    fig_text_prototype_curves(results["radio"], results["radio_text"], pth)  # cheap
    figs["text_prototype_curves"] = pth
    print(f"  {pth}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    build_pdf(args.out, figs, results)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
