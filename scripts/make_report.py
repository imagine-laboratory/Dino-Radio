"""Build the PDF report: RAE reconstruction + few-shot detection.

Generates every figure from the cached artefacts, then lays out a PDF with
reportlab. Re-runnable: delete reports/figures/ to force regeneration.

    python scripts/make_report.py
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
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (  # noqa: E402
    descriptors, evaluate, match, patch_labels, peaks, pick_threshold,
)

# Categorical slots 1-3 of the reference palette, in fixed order. The runnable
# validator needs node, which is not installed here; these are the palette's
# pre-validated default triple used unchanged rather than hand-picked hues.
C_RGB, C_DEPTH, C_BOTH = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8880", "#e6e5e1"
SURFACE = "#fcfcfb"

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


def fig_reconstruction(kind: str, out: Path, n: int = 3) -> Path:
    orig_dir = Path(f"exports/test_{kind}/all")
    recon_dir = Path(f"exports/recon_{kind}/RAE-pretrained-bs8-bf16")
    files = sorted(orig_dir.glob("*.png"))
    idx = np.linspace(0, len(files) - 1, n).astype(int)

    fig, axes = plt.subplots(n, 3, figsize=(7.2, 2.45 * n))
    for r, i in enumerate(idx):
        a = np.asarray(Image.open(files[i]).convert("RGB")).astype(np.float32)
        b = np.asarray(Image.open(recon_dir / f"{i:06d}.png").convert("RGB")).astype(np.float32)
        d = np.abs(a - b).mean(2)
        for c, (im, ttl, kw) in enumerate([
            (a / 255, "original", {}),
            (b / 255, "reconstruction", {}),
            (d, "absolute error", dict(cmap="magma", vmin=0, vmax=80)),
        ]):
            ax = axes[r, c]
            ax.imshow(im, **kw)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(ttl, color=INK, fontsize=9, pad=6)
        psnr = 10 * np.log10(255**2 / ((a - b) ** 2).mean())
        axes[r, 0].set_ylabel(f"{psnr:.1f} dB", color=MUTED, fontsize=8)
    fig.suptitle(f"{kind.upper()} reconstruction — pretrained RAE, no fine-tuning",
                 color=INK, fontsize=10, y=0.995)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_detection_curves(res: dict, out: Path) -> Path:
    shots = sorted({int(k) for m in res["results"].values() for k in m})
    series = [("rgb", "RGB", C_RGB), ("depth", "Depth", C_DEPTH),
              ("rgb+depth", "RGB + Depth", C_BOTH)]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, key, label in [
        (axes[0], "f1", "F1  (higher is better)"),
        (axes[1], "count_mae", "Count error, objects per image  (lower is better)"),
    ]:
        ends = []
        for m, name, col in series:
            y = [res["results"][m][str(s)][key] for s in shots]
            ax.plot(shots, y, "-o", color=col, lw=2, ms=6, label=name,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
            if key == "f1":
                sd = [res["results"][m][str(s)].get("f1_std", 0) for s in shots]
                ax.fill_between(shots, np.array(y) - np.array(sd),
                                np.array(y) + np.array(sd), color=col, alpha=0.10, lw=0)
            ends.append([y[-1], col])

        if key != "f1":
            for yv, col in ends:
                ax.annotate(f"{yv:.2f}", (shots[-1], yv), xytext=(8, 0),
                            textcoords="offset points", color=col, fontsize=8,
                            va="center", fontweight="bold", annotation_clip=False)

        ax.set_xscale("log"); ax.set_xticks(shots)
        ax.set_xticklabels([str(s) for s in shots])
        ax.set_xlabel("support images (annotated)", color=INK2)
        ax.set_title(label, color=INK, fontsize=9, loc="left", pad=10)
        ax.grid(axis="y", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(shots[0] * 0.85, shots[-1] * 1.45)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def _boxes_from_peaks(pk, wh):
    if len(pk) == 0:
        return np.zeros((0, 4), np.float32)
    return np.stack([pk[:, 0], pk[:, 1],
                     np.full(len(pk), wh[0]), np.full(len(pk), wh[1])], 1)


def fig_detection_qualitative(h5_path, cache, out: Path, n_shot=10, seed=0, n_img=3):
    from src.data.pineapple import PineappleH5
    import h5py

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr, rva, dva, bva, grid = (b["rtr"], b["dtr"], b["btr"], b["rva"],
                                          b["dva"], b["bva"], b["grid"])
    va = PineappleH5(h5_path, "val", size=544, augment=False, render_box_targets=False)
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    lab_tr = np.stack([patch_labels(x, grid) for x in btr])

    rng = np.random.default_rng(seed)
    blocks = rng.permutation(np.unique(tr_block))[:n_shot]
    pick = np.array([rng.choice(np.nonzero(tr_block == bb)[0]) for bb in blocks])
    sup_boxes = [btr[i] for i in pick]
    wh = np.concatenate([x[:, 2:] for x in sup_boxes if len(x)])
    box_wh = wh.mean(0)
    ls = lab_tr[pick].ravel()

    # Pick busy images from DIFFERENT capture blocks -- val frames inside one
    # block are near-duplicates, and picking the top-3 by box count alone
    # returns three views of the same plants.
    va_block = np.array([block[va.indices[i]] for i in va_rows])
    order, seen = [], set()
    for i in np.argsort([-len(x) for x in bva]):
        if va_block[i] in seen:
            continue
        seen.add(va_block[i])
        order.append(i)
        if len(order) == n_img:
            break
    modes = [("rgb", "RGB", C_RGB), ("depth", "Depth", C_DEPTH),
             ("rgb+depth", "RGB + Depth", C_BOTH)]

    fig, axes = plt.subplots(n_img, 4, figsize=(9.4, 2.45 * n_img))
    for r, k in enumerate(order):
        img = ((va[va_rows[k]]["rgb"].numpy().transpose(1, 2, 0) + 1) * 127.5)
        img = img.clip(0, 255).astype(np.uint8)
        ax = axes[r, 0]
        ax.imshow(img)
        for cx, cy, w, h in bva[k]:
            ax.add_patch(plt.Rectangle(((cx - w / 2) * 544, (cy - h / 2) * 544),
                                       w * 544, h * 544, fill=False,
                                       edgecolor="white", lw=1.6))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(f"ground truth  ({len(bva[k])} boxes)", color=INK, fontsize=9, pad=6)

        for c, (m, name, col) in enumerate(modes, start=1):
            fs = descriptors(rtr, dtr, m)[pick].flatten(0, 2).numpy()
            pos, neg = fs[ls == 1], fs[ls == 0]
            pp = pos.mean(0) / (np.linalg.norm(pos.mean(0)) + 1e-9)
            pn = neg.mean(0) / (np.linalg.norm(neg.mean(0)) + 1e-9)
            proto = pp - pn
            sup_scores = list((fs @ proto).reshape(len(pick), grid, grid))
            thr = pick_threshold(sup_scores, sup_boxes, min_dist)
            q = (descriptors(rva, dva, m).flatten(0, 2).numpy() @ proto)
            q = q.reshape(len(rva), grid, grid)[k]
            pk = peaks(q, min_dist, thr)
            tp, fp, fn = match(pk, bva[k])

            ax = axes[r, c]
            ax.imshow(img)
            ax.imshow(np.kron(q, np.ones((544 // grid,) * 2)), cmap="magma",
                      alpha=0.30, extent=(0, 544, 544, 0))
            for cx, cy in pk:
                ax.add_patch(plt.Rectangle(((cx - box_wh[0] / 2) * 544,
                                            (cy - box_wh[1] / 2) * 544),
                                           box_wh[0] * 544, box_wh[1] * 544,
                                           fill=False, edgecolor=col, lw=1.6))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(name, color=col, fontsize=9, pad=6, fontweight="bold")
            ax.set_xlabel(f"{tp} hit · {fp} false · {fn} missed", color=MUTED, fontsize=7.5)
    fig.suptitle(f"Few-shot detection from {n_shot} support images — "
                 "score map overlaid, boxes at detected peaks",
                 color=INK, fontsize=10, y=0.998)
    fig.tight_layout()
    fig.savefig(out, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def build_pdf(out: Path, figs: dict, recon: dict, det: dict) -> None:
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
                            rightMargin=18 * mm, title="DepthLoRA-RAE report")
    S = []
    W = doc.width

    # ---------------------------------------------------------------- title
    S.append(Paragraph("DepthLoRA-RAE — pretrained RAE reconstruction and "
                       "few-shot pineapple detection", H1))
    S.append(Paragraph(
        "Two experiments on the pineapple aerial dataset, both using a "
        "<b>frozen</b> DINOv2 encoder and <b>no training of our own</b>. The first "
        "measures how well the published RAE autoencoder reproduces our images "
        "out of the box. The second asks how few labelled images are needed to "
        "find pineapples, and whether the depth channel helps.", BODY))

    # ------------------------------------------------- 1. reconstruction
    S.append(Paragraph("1. Reconstruction with pretrained RAE", H2))
    S.append(Paragraph(
        "<b>What RAE is.</b> A Representation Autoencoder compresses an image "
        "with a frozen self-supervised vision backbone instead of a learned "
        "encoder. A 512×512 image is resized to 448 and passed through DINOv2-B, "
        "which cuts it into 14×14 pixel patches and describes each one with a "
        "768-number vector — a 32×32 grid of descriptors, the <i>latent</i>. A "
        "separately trained ViT-XL decoder turns that grid back into pixels. "
        "The encoder is never trained; all of RAE's skill lives in the decoder.", BODY))
    S.append(Paragraph(
        "<b>What we ran.</b> We used the authors' released weights "
        "(<font face='Courier' size='8'>ViTXL_n08_i512</font>, DINOv2-B encoder, "
        "noise τ=0.8) and the authors' own reconstruction script, unmodified. The "
        "only thing we changed is the dataset. Our test frames were exported as "
        "512×512 PNGs so RAE's own cropping is a no-op and the model sees exactly "
        "the pixels our training pipeline would serve. <b>Nothing was fine-tuned "
        "on pineapples</b> — this is the published ImageNet model applied cold.", BODY))
    S.append(Paragraph(
        "<b>Two experiments.</b> The RGB run feeds the colour photograph. The "
        "depth run feeds the depth map — a single-channel image where brighter "
        "means nearer — copied into three channels so the RGB-shaped network "
        "accepts it. That second run asks a specific question: can a decoder that "
        "has only ever seen photographs also reproduce a depth map?", BODY))

    n = recon["n"]
    rows = [["", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "KID ↓", "rFID ↓"]]
    for key, name in (("rgb", "RGB"), ("depth", "Depth (3-channel)")):
        d = recon[key]
        rows.append([name, f"{d['psnr']:.2f} ± {d['psnr_sem']:.2f}",
                     f"{d['ssim']:.3f}", f"{d['lpips_alex']:.3f}",
                     f"{d['kid']:.4f}", f"{d['rfid']:.1f}"])
    S.append(Spacer(1, 6))
    S.append(table(rows, [W * 0.26] + [W * 0.148] * 5,
                   highlight=[(2, 1), (2, 2), (2, 3)]))
    S.append(Paragraph(
        f"Measured on the {n}-frame test split. ↑ higher is better, ↓ lower is "
        "better. PSNR/SSIM/LPIPS are per-image and reliable at this sample size; "
        "rFID is heavily biased at a few hundred images and is only comparable "
        "against another run measured the same way — never against RAE's "
        "published rFID of 0.57 on 50 000 ImageNet images.", CAP))

    S.append(Paragraph(
        "<b>How to read this.</b> Depth reconstructs far better than colour on "
        "every metric — 6.2 dB more PSNR and double the SSIM — from a decoder "
        "that has never seen a depth map. Depth maps are smooth and slowly "
        "varying, so they fit comfortably inside a 32×32 latent. The colour "
        "images do not: this scene is a dense mat of thin leaf blades, so almost "
        "every pixel sits on an edge, and shifting an edge by one or two pixels "
        "wrecks PSNR while leaving the picture perfectly recognisable. Blurring "
        "both images slightly before scoring recovers about 5 dB, which confirms "
        "the error is fine-detail placement rather than a broken reconstruction. "
        "There is also a systematic colour shift: the decoder pulls our grey-blue "
        "foliage towards the saturated green of ImageNet vegetation.", BODY))

    S.append(PageBreak())
    S.append(Paragraph("1.1 Reconstruction examples", H2))
    for kind in ("rgb", "depth"):
        S.append(RLImage(str(figs[f"recon_{kind}"]), width=W, height=W * 0.99))
        S.append(Paragraph(
            f"{kind.upper()}: original, RAE reconstruction, and absolute error "
            "(brighter = larger error). Per-row PSNR at the left. In the RGB "
            "panels the error traces every leaf edge — the structure is right and "
            "the placement is off by a pixel or two.", CAP))
        S.append(Spacer(1, 8))

    # ------------------------------------------------------ 2. detection
    S.append(PageBreak())
    S.append(Paragraph("2. Few-shot pineapple detection", H2))
    S.append(Paragraph(
        "<b>The question.</b> Annotating boxes is the expensive part of an "
        "agricultural pipeline. How many labelled images do we actually need if "
        "we lean on a frozen foundation model — and does the depth channel earn "
        "its place?", BODY))
    S.append(Paragraph(
        "<b>The pipeline, step by step.</b>", BODY))
    steps = [
        "<b>Pick a support set.</b> N labelled training images, drawn from N "
        "<i>different</i> capture blocks so that \"10 images\" means ten genuinely "
        "different viewpoints rather than ten near-identical video frames.",
        "<b>Describe every patch.</b> Each image goes through frozen DINOv2-B at "
        "448 px, giving a 32×32 grid of 768-number patch descriptors. Depth maps "
        "go through the same encoder, copied to three channels.",
        "<b>Turn the boxes into region proposals.</b> In the support images, "
        "patches close to the centre of a labelled box are <i>positive</i> "
        "examples; patches clear of every box are <i>background</i>. Patches in "
        "the ring between are ignored, since they are neither cleanly.",
        "<b>Average into two prototypes.</b> All positive descriptors are averaged "
        "into one \"pineapple\" vector; all background descriptors into one "
        "\"not pineapple\" vector. This is the entire model — two vectors.",
        "<b>Score the query images.</b> Every patch of every validation image gets "
        "a score (below).",
        "<b>Turn scores into boxes.</b> Keep local maxima of the score map that "
        "are at least one object-diameter apart, and draw a box at each, sized "
        "from the average box in the support set.",
    ]
    for i, s in enumerate(steps, 1):
        S.append(Paragraph(f"{i}. {s}", ParagraphStyle(
            "step", BODY, leftIndent=10, spaceAfter=3)))

    S.append(Paragraph(
        "<b>How similarity is measured.</b> Every descriptor is scaled to unit "
        "length, so the dot product between two of them is the cosine of the "
        "angle between them: +1 identical, 0 unrelated. A patch's score is the "
        "<b>prototype margin</b> — its cosine to the pineapple prototype "
        "<i>minus</i> its cosine to the background prototype. Subtracting the "
        "background term is not a detail: this field is leaf texture everywhere, "
        "and leaf is not far from crown in descriptor space, so raw similarity to "
        "the pineapple prototype mostly measures \"is this a plant\". The "
        "difference measures \"is this more crown-like than the surrounding "
        "canopy\", which is the actual question.", BODY))
    S.append(Paragraph(
        "<b>Combining RGB and depth.</b> Each modality's descriptor is normalised "
        "to unit length <i>first</i>, then the two are concatenated into one "
        "1536-number vector and normalised again. Normalising first matters — "
        "otherwise whichever modality happens to have larger numbers would "
        "dominate the cosine regardless of how informative it is.", BODY))
    S.append(Paragraph(
        "<b>Nothing here is trained.</b> The only fitted quantities are the two "
        "prototype vectors, the box size, and the score threshold — and all of "
        "them come from the support images alone. The threshold in particular is "
        "chosen by maximising F1 <i>on the support images</i>, never on the "
        "validation set, so these are honest few-shot numbers rather than numbers "
        "tuned on what they are scored against.", BODY))

    S.append(PageBreak())
    S.append(Paragraph("2.1 Results", H2))
    S.append(RLImage(str(figs["curves"]), width=W, height=W * 0.43))
    S.append(Paragraph(
        f"Mean of {det['seeds']} random support draws; shaded band is ±1 standard "
        "deviation across draws. Evaluated on all "
        f"{det['n_val_images']} annotated validation images "
        f"({det['n_val_boxes']} boxes).", CAP))
    S.append(Spacer(1, 8))

    shots = sorted({int(k) for m in det["results"].values() for k in m})
    rows = [["Support images"] + [str(s) for s in shots]]
    for m, name in (("rgb", "RGB — F1"), ("depth", "Depth — F1"),
                    ("rgb+depth", "RGB+Depth — F1")):
        rows.append([name] + [f"{det['results'][m][str(s)]['f1']:.3f}" for s in shots])
    for m, name in (("rgb", "RGB — count err"), ("depth", "Depth — count err"),
                    ("rgb+depth", "RGB+Depth — count err")):
        rows.append([name] + [f"{det['results'][m][str(s)]['count_mae']:.2f}"
                              for s in shots])
    S.append(table(rows, [W * 0.28] + [W * 0.144] * len(shots)))
    S.append(Paragraph(
        "F1 counts a detection as correct when its centre falls inside a "
        "ground-truth box. Count error is the average absolute difference between "
        "the number of pineapples found and the number annotated, per image — the "
        "number that matters for yield estimation.", CAP))

    S.append(Paragraph(
        "<b>What the numbers say.</b> Three things stand out. First, the curve is "
        "flat: going from 1 support image to 20 moves F1 by roughly 0.10, and most "
        "of that is gained by the fourth image. The frozen encoder already knows "
        "what a pineapple crown looks like — the labels mostly calibrate a "
        "threshold. Second, <b>depth alone is as good as colour, and clearly "
        "better at counting</b>: at 10 support images depth reaches a count error "
        "of 0.93 pineapples per image against 1.52 for RGB. That makes physical "
        "sense, since a crown stands proud of the surrounding canopy and shows up "
        "as a bump in depth regardless of how it is lit or how green it is. "
        "Third, combining the two gives the best F1 at 10 images (0.767) but does "
        "not dominate everywhere; the two modalities are largely telling us the "
        "same thing, which is expected because the depth map was itself estimated "
        "from the colour image.", BODY))
    S.append(Paragraph(
        "<b>Where it fails.</b> Recall is consistently higher than precision, so "
        "the method over-reports. Inspection shows the misses are mostly adjacent "
        "pineapples merging into a single blob on the 32×32 grid, plus small or "
        "edge-clipped fruit. That is a resolution limit rather than a labelling "
        "limit, which is why more support images do not fix it.", BODY))

    S.append(PageBreak())
    S.append(Paragraph("2.2 Detection examples", H2))
    S.append(RLImage(str(figs["qualitative"]), width=W, height=W * 0.80))
    S.append(Paragraph(
        "Left: annotated boxes in white. Right: the score map for each modality "
        "overlaid (brighter = more crown-like), with a box drawn at every detected "
        "peak. Counts beneath each panel are hits, false positives and misses for "
        "that image. All three modalities are driven by 10 support images.", CAP))

    doc.build(S)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/fewshot_448.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/DepthLoRA-RAE_report.pdf"))
    ap.add_argument("--force", action="store_true", help="regenerate figures that exist")
    args = ap.parse_args()

    figdir = Path("reports/figures")
    figdir.mkdir(parents=True, exist_ok=True)
    recon = json.loads(Path("reports/baseline_pretrained_rae.json").read_text())
    det = json.loads(Path("reports/fewshot_detection.json").read_text())

    def need(path):
        return args.force or not path.exists()

    figs = {}
    print("figures:")
    for kind in ("rgb", "depth"):
        pth = figdir / f"recon_{kind}.png"
        if need(pth):
            fig_reconstruction(kind, pth)
        figs[f"recon_{kind}"] = pth
        print(f"  {pth}{'' if need(pth) else '  (cached)'}")
    pth = figdir / "detection_curves.png"
    fig_detection_curves(det, pth)          # cheap, always refresh
    figs["curves"] = pth
    print(f"  {pth}")
    pth = figdir / "detection_qualitative.png"
    if need(pth):
        fig_detection_qualitative(args.h5, args.cache, pth)
        print(f"  {pth}")
    else:
        print(f"  {pth}  (cached)")
    figs["qualitative"] = pth

    build_pdf(args.out, figs, recon, det)
    print(f"\nwrote {args.out}  ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
