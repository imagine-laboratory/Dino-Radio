"""Build the PDF report: RAE baseline, trained decoders, few-shot detection.

Generates every figure from the cached artefacts, then lays out a PDF with
reportlab. Re-runnable: delete reports/figures/ to force regeneration.

Reads three metric files, none of which it computes itself:

    reports/baseline_pretrained_rae.json  §1, from RAE's sampler + eval_recon.py
    reports/stage1_decoders.json          §2, from eval_stage1.py + eval_recon.py
    reports/fewshot_detection.json        §3, from fewshot_detection.py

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

# Section 2 encodes *decoder*, not modality. The CNN family shares a hue and
# the ViT family shares another, so the two variant pairs read as pairs. Light
# tint = the weaker arm of each pair.
#
# The untrained baseline and vit-freeze are NOT in this list: this report was
# rebuilt after the disc_ramp_frac update using only runs/exports available in
# this checkout, and neither arm's reconstruction images were regenerated
# (their §2.1/§2.3 *numbers* are still current -- see reports/stage1_decoders.json
# -- only the pixel-comparison figures are short one column each as a result).
C_RGB_L, C_DEPTH_L = "#8fbdf0", "#f5ab8a"
DECODERS = [
    ("conv-scratch", "Conv\n(from scratch)", C_RGB_L),
    ("conv-bottleneck", "Conv + deep\nbottleneck", C_RGB),
    ("vit-finetuned", "ViT-XL\n(full fine-tune)", C_DEPTH),
]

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


def fig_decoder_comparison(kind: str, out: Path, n: int = 3) -> Path:
    """One row per test frame: original, then each decoder's reconstruction."""
    orig_dir = Path(f"exports/test_{kind}/all")
    files = sorted(orig_dir.glob("*.png"))
    idx = np.linspace(0, len(files) - 1, n).astype(int)
    cols = len(DECODERS) + 1

    fig, axes = plt.subplots(n, cols, figsize=(2.05 * cols, 2.25 * n))
    for r, i in enumerate(idx):
        a = np.asarray(Image.open(files[i]).convert("RGB")).astype(np.float32)
        panels = [(a, "original", None)]
        for tag, name, col in DECODERS:
            b = np.asarray(Image.open(Path(f"exports/recon_{kind}/{tag}/{i:06d}.png")
                                      ).convert("RGB")).astype(np.float32)
            panels.append((b, name, col))

        for c, (im, ttl, col) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im / 255)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(ttl, color=col or INK, fontsize=7.5, pad=5,
                             fontweight="bold" if col else "normal")
            if c:
                psnr = 10 * np.log10(255**2 / ((a - im) ** 2).mean())
                ax.set_xlabel(f"{psnr:.1f} dB", color=col, fontsize=7.5,
                              fontweight="bold")
    what = ("RGB reconstruction" if kind == "rgb" else
            "Depth — predicted from RGB alone by every arm pictured (see §1 for "
            "the baseline's autoencoded depth numbers)")
    fig.suptitle(what, color=INK, fontsize=10, y=0.998)
    # Default padding lets a row's dB label touch the next row's image.
    fig.tight_layout(h_pad=1.6)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def _blockiness(a: np.ndarray, stride: int = 16) -> float:
    """Mean |horizontal step| on the patch grid vs off it. 1.0 = no seam."""
    d = np.abs(np.diff(a, axis=-1))
    on_grid = (np.arange(d.shape[-1]) + 1) % stride == 0
    return d[..., on_grid].mean() / d[..., ~on_grid].mean()


SEAM_ARMS_2_2 = [("conv-bottleneck", "Conv + deep bottleneck", C_RGB),
                 ("vit-finetuned", "ViT-XL, full fine-tune", C_DEPTH)]
SEAM_ARMS_2_3 = [("vit-finetuned", "ViT-XL, RGB critic", C_DEPTH),
                 ("vit-jointdisc", "ViT-XL, joint RGB+D critic", C_BOTH)]


def fig_patch_seams(out: Path, arms: list[tuple[str, str, str]], title: str,
                    i: int = 173, y: int = 180, x: int = 180, s: int = 160) -> Path:
    """Zoomed depth crop: the ViT token stride is visible as a 16 px tiling."""
    orig = sorted(Path("exports/test_depth/all").glob("*.png"))
    panels = [(orig[i], "ground truth", INK)] + [
        (Path(f"exports/recon_depth/{tag}") / f"{i:06d}.png", name, col)
        for tag, name, col in arms
    ]

    # Ratios are measured over the whole test split, not this one crop.
    idx = np.linspace(0, len(orig) - 1, 40).astype(int)
    ratios = {}
    for p, name, _ in panels:
        d = p.parent if p.parent.name != "all" else None
        stack = np.stack([np.asarray(Image.open(
            orig[k] if d is None else d / f"{k:06d}.png").convert("L"),
            dtype=np.float64) for k in idx])
        ratios[name] = _blockiness(stack)

    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 3.35))
    for ax, (p, name, col) in zip(axes, panels):
        crop = np.asarray(Image.open(p).convert("L"))[y:y + s, x:x + s]
        ax.imshow(crop, cmap="gray", interpolation="nearest")
        ax.set_title(name, color=col, fontsize=9, pad=6,
                     fontweight="bold" if col != INK else "normal")
        ax.set_xlabel(f"seam ratio {ratios[name]:.2f}", color=col, fontsize=8.5,
                      fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    fig.suptitle(title, color=INK, fontsize=10, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_stage1_curves(out: Path) -> Path:
    """Validation PSNR against training step for both trained decoders."""
    runs = [("runs/stage1_conv", "Conv (from scratch)", C_RGB_L, (0, (4, 2))),
            ("runs/stage1_conv_bottleneck", "Conv + deep bottleneck", C_RGB, "-"),
            ("runs/stage1_vit_freeze", "ViT-XL (last 6 blocks)", C_DEPTH_L, (0, (4, 2))),
            # stage1_vit_fix_2: adaptive-weight fix + the disc_ramp_frac=0.125
            # GAN-weight ramp, superseding the runs/stage1_vit arm this report
            # used previously.
            ("runs/stage1_vit_fix_2", "ViT-XL (full fine-tune)", C_DEPTH, "-"),
            ("runs/stage1_vit_jointdisc_2", "ViT-XL (joint RGB+D critic)", C_BOTH, "-")]
    hist = {p: json.loads((Path(p) / "history.json").read_text()) for p, *_ in runs}
    # Both arms share the RAE loss schedule, so the GAN switches on at the same
    # step for both; marking it explains the dip that follows.
    gan_start = int(0.5 * 20000)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, key, ttl in [
        (axes[0], "val_psnr_rgb", "RGB reconstruction — val PSNR (dB)"),
        (axes[1], "val_psnr_depth", "Depth from RGB — val PSNR (dB)"),
    ]:
        for p, name, col, dash in runs:
            h = hist[p]
            ax.plot([e["step"] for e in h], [e[key] for e in h],
                    color=col, ls=dash, lw=1.9, label=name)
        ax.axvline(gan_start, color=MUTED, lw=1, ls=(0, (4, 3)))
        # Top of the axis: the legend sits bottom-right and the curves peak here.
        ax.annotate("adversarial loss on", (gan_start, ax.get_ylim()[1]),
                    xytext=(5, -10), textcoords="offset points",
                    color=MUTED, fontsize=7.5, va="top")
        ax.set_xlabel("training step", color=INK2)
        ax.set_title(ttl, color=INK, fontsize=9, loc="left", pad=10)
        ax.grid(axis="y", lw=0.6)
        ax.set_axisbelow(True)
    # Five series will not fit inside either panel without covering the curves.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK2,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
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


def build_pdf(out: Path, figs: dict, recon: dict, det: dict, stage1: dict) -> None:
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
        "Three experiments on the pineapple aerial dataset, all sharing one "
        "<b>frozen</b> DINOv2 encoder. §1 measures how well the published RAE "
        "autoencoder reproduces our images out of the box, with no training at "
        "all. §2 trains four decoders on top of that frozen latent — two "
        "convolutional, from scratch, and two starting from RAE's pretrained "
        "ViT-XL — to reconstruct <b>colour and depth together from the colour "
        "image alone</b>. §3 asks how few labelled images are needed to find "
        "pineapples, and whether the depth channel helps.", BODY))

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
    if figs.get("recon_rgb") is not None:
        for kind in ("rgb", "depth"):
            S.append(RLImage(str(figs[f"recon_{kind}"]), width=W, height=W * 0.99))
            S.append(Paragraph(
                f"{kind.upper()}: original, RAE reconstruction, and absolute error "
                "(brighter = larger error). Per-row PSNR at the left. In the RGB "
                "panels the error traces every leaf edge — the structure is right and "
                "the placement is off by a pixel or two.", CAP))
            S.append(Spacer(1, 8))
    else:
        S.append(Paragraph(
            "<i>Figure omitted this pass.</i> The untrained baseline's own "
            "reconstruction images (exports/recon_{rgb,depth}/RAE-pretrained-bs8-bf16, "
            "produced by RAE's own external sampler script) are not present in "
            "this checkout and were not regenerated as part of the "
            "disc_ramp_frac update — that pipeline is unrelated to the "
            "training-schedule change §2/§2.3 report on. The §1 table above is "
            "unaffected; it is read straight from reports/baseline_pretrained_rae.json, "
            "computed the same way before this update.", BODY))

    # --------------------------------------------- 2. trained decoders
    S.append(PageBreak())
    S.append(Paragraph("2. Training a decoder on our data: pretrained ViT against "
                       "CNN from scratch", H2))
    S.append(Paragraph(
        "<b>The change from §1.</b> The encoder is the same frozen DINOv2-B and "
        "the latent is the same 32×32×768 grid; the only thing that moves is the "
        "decoder. It is now trained on our pineapple frames, and it emits "
        "<b>four</b> channels instead of three — R, G, B and depth. Critically, "
        "<b>the input is the colour image alone</b>. The encoder never sees a "
        "depth map, so depth has to be recovered from whatever the frozen "
        "features already carry about scene geometry. A ridge probe on those "
        "same frozen features reaches R² 0.70 for depth, which is what made this "
        "worth attempting.", BODY))
    S.append(Paragraph(
        "<b>Why four decoders.</b> The interesting question is whether RAE's "
        "pretrained decoder is worth keeping once we have in-domain data. "
        "Answering it needs both families, because swapping the architecture and "
        "the initialisation at the same time would confound \"convolutions suit "
        "this texture\" with \"ImageNet pretraining transfers\". So there are two "
        "families of two:", BODY))
    arms = [
        "<b>Conv, from scratch.</b> A pixel-shuffle upsampler with residual "
        "blocks, no pretraining of any kind, sized to be trainable on a few "
        "thousand images.",
        "<b>Conv + deep bottleneck.</b> The same decoder with its bottleneck "
        "deepened from 2 residual blocks to 6. Those blocks sit at the 32×32 "
        "token grid, <i>before</i> any upsampling, so this buys reasoning across "
        "patches at full latent width — where a from-scratch decoder is weakest — "
        "for 19 M extra parameters and no change to the upsampling path.",
        "<b>ViT-XL, last 6 blocks.</b> RAE's released decoder with its output "
        "head widened from 3 to 4 channels, but only its final 6 transformer "
        "blocks of 28 (plus the head) allowed to move. The cheap option: 90 M "
        "trainable parameters instead of 417 M.",
        "<b>ViT-XL, full fine-tune.</b> The same model with everything trainable.",
    ]
    for i, s in enumerate(arms, 1):
        S.append(Paragraph(f"{i}. {s}", ParagraphStyle(
            "arm", BODY, leftIndent=10, spaceAfter=3)))
    S.append(Paragraph(
        "The two pairs ask a matched question. Within the CNN family: does more "
        "capacity at the bottleneck help? Within the ViT family: how much of the "
        "pretrained decoder has to move for the transfer to pay off?", BODY))
    S.append(Paragraph(
        "<b>What is held constant.</b> Everything else. All four arms run RAE's own "
        "stage-1 recipe: 20 000 steps, cosine learning rate with warmup, latent "
        "noising at τ=0.8, an L1 + perceptual objective with a PatchGAN "
        "discriminator, and an EMA of the decoder weights. The discriminator "
        "schedule is not quite uniform across the four any more: three arms — "
        "both CNNs and the full fine-tune — ramp the adversarial G-loss weight "
        "linearly from 0 to full strength over steps 10 000-12 500 "
        "(disc_ramp_frac=0.125) instead of switching it on in one step, a change "
        "made after the original instant switch measurably disrupted "
        "reconstruction quality on this low-diversity dataset (§2.1 below). The "
        "frozen-trunk arm was not re-run and still uses the original instant "
        "switch at step 10 000, so it remains the one arm where ‘halfway mark’ "
        "means a single step rather than a ramp. The reported model is the EMA. "
        "Depth is supervised with an L1 term plus a gradient term, so edges in "
        "the depth map are penalised for being in the wrong place rather than "
        "only for being the wrong height.", BODY))

    R = stage1["runs"]
    ARMS = [("conv-scratch", "Conv, from scratch"),
            ("conv-bottleneck", "Conv + deep bottleneck"),
            ("vit-freeze", "ViT-XL, last 6 blocks"),
            ("vit-finetuned", "ViT-XL, full fine-tune")]
    S.append(Spacer(1, 6))
    S.append(table(
        [["", "Initialisation", "Total params", "Trainable", "Batch"]] +
        [[label, "random" if R[k]["init"] == "random" else "RAE ViTXL_n08_i512",
          f"{R[k]['params_m']:.1f} M", f"{R[k]['trainable_m']:.1f} M",
          str(R[k]["batch"])] for k, label in ARMS],
        [W * 0.28, W * 0.26, W * 0.16, W * 0.16, W * 0.12]))
    S.append(Paragraph(
        "All four at 20 000 steps. Batch size is not a free choice — it is what "
        "fits in 24 GB at 512 px for each decoder. Freezing does not shrink the "
        "batch, because the frozen blocks still run a forward pass; it only "
        "removes their gradients and optimiser state.", CAP))

    S.append(Paragraph("2.1 Results", H2))
    S.append(Paragraph(
        "<b>Colour.</b> Directly comparable to §1: same input, same output, same "
        "test frames, same metric code.", BODY))
    head = ["", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "KID ↓", "rFID ↓"]

    def metric_row(name, d):
        return [name, f"{d['psnr']:.2f} ± {d['psnr_sem']:.2f}", f"{d['ssim']:.3f}",
                f"{d['lpips_alex']:.3f}", f"{d['kid']:.4f}", f"{d['rfid']:.1f}"]

    widths = [W * 0.30] + [W * 0.14] * 5
    S.append(Spacer(1, 4))
    S.append(table([head, metric_row("Pretrained RAE (§1) — untrained", recon["rgb"])] +
                   [metric_row(label, R[k]["rgb"]) for k, label in ARMS],
                   widths, highlight=[(5, 1), (5, 2), (5, 3)]))
    S.append(Spacer(1, 10))
    S.append(Paragraph(
        "<b>Depth.</b> Read this table carefully. The baseline row <i>autoencodes</i> "
        "depth — a depth map went in and a depth map came out. The four trained "
        "rows <i>predict</i> depth having seen only colour. The numbers are on the "
        "same scale but the task is not the same, and the trained arms have the "
        "much harder one.", BODY))
    S.append(Spacer(1, 4))
    S.append(table([head,
                    metric_row("Pretrained RAE — autoencoded", recon["depth"])] +
                   [metric_row(label + " — predicted", R[k]["depth"])
                    for k, label in ARMS],
                   widths, highlight=[(5, 1), (5, 2)]))
    S.append(Paragraph(
        f"Both tables: {stage1['n']}-frame test split, EMA weights, bf16. rFID at "
        "this N is bias-dominated and is only comparable down a column of this "
        "report.", CAP))

    S.append(Spacer(1, 10))
    S.append(Paragraph(
        "<b>Full fine-tuning wins, and the emphasis is on <i>full</i>.</b> The "
        "fully fine-tuned ViT is best on every per-image metric of both outputs: "
        "18.95 dB on colour against 16.59 for the untrained baseline, and LPIPS "
        "0.155 against 0.217. The gain decomposes cleanly. Training on pineapple "
        "at all is worth about <b>+0.73 dB</b> — that is the from-scratch CNN, "
        "with no pretraining whatsoever and 22 M parameters, already beating a "
        "417 M parameter ImageNet decoder. Starting from RAE's weights and letting "
        "everything move is worth a further <b>+1.63 dB</b>. The two effects are "
        "additive, and the pretrained initialisation contributes more than twice "
        "what in-domain data alone does.", BODY))
    S.append(Paragraph(
        "<b>But the frozen trunk does not survive the adversarial phase.</b> "
        "Training only the last 6 blocks and the head — 90 M parameters, twice "
        "the larger CNN and four times the smaller — finishes at <b>16.58 dB</b> "
        "on colour, against "
        "16.59 for the untrained baseline. With standard errors near 0.11 on "
        "both, 20 000 steps bought nothing measurable. The training curves show "
        "that this is <i>not</i> a failure to learn, and the distinction matters. "
        "At step 10 000, immediately before the discriminator switches on, this "
        "arm stood at <b>17.02 dB</b> — ahead of both CNNs and second only to the "
        "full fine-tune. It then crashed to 10.60 dB, some 3 dB deeper than any "
        "other arm, and clawed back only to 15.83, giving up 1.19 dB against its "
        "own peak where the other three gave up about 0.6.", BODY))
    S.append(Paragraph(
        "So 90 M trainable parameters are ample to fit a reconstruction "
        "objective, but not to re-fit the model when an adversarial term starts "
        "pushing on texture with 78% of the trunk pinned at ImageNet values. The "
        "spare capacity that full fine-tuning appears not to need during the "
        "reconstruction phase is exactly what the adversarial phase consumes. The "
        "practical reading is narrow and useful: under this recipe partial "
        "fine-tuning is not a cheap fraction of full fine-tuning, and anyone who "
        "must freeze most of the decoder should weaken, delay or drop the "
        "discriminator rather than run the schedule unchanged.", BODY))
    S.append(Paragraph(
        "<b>Depth is where freezing hurts most, and the reason is instructive.</b> "
        "The frozen-trunk ViT is the worst arm on depth by a wide margin — LPIPS "
        "0.322 and rFID 122.3, roughly triple every other trained arm — and it is "
        "the only one that fails to beat the baseline's autoencoded 22.83 dB. The "
        "cause is specific and visible: it <b>tiles</b>. A ViT decoder rebuilds "
        "each 16 px patch semi-independently, and blending those patches into a "
        "continuous surface is work the network has to learn. Measuring the mean "
        "brightness step across patch boundaries against the mean step elsewhere "
        "gives 1.05 for the ground truth and 1.02 for both CNNs, which have no "
        "token stride to leave a mark at; the full fine-tune reaches 2.23 and the "
        "frozen trunk <b>3.74</b>. §2.2 shows the crop. The seams cost little "
        "PSNR — they are thin and low-amplitude — but LPIPS and Inception "
        "features are acutely sensitive to periodic structure, which is why those "
        "columns blow out while PSNR only slips. This is the exact failure mode "
        "the convolutional decoder was included to avoid, and the measurement "
        "confirms it: the frozen blocks are where cross-patch blending would have "
        "to happen, and pinning them leaves the last six blocks unable to hide "
        "the grid.", BODY))
    S.append(Paragraph(
        "<b>The deeper bottleneck's colour benefit turns out to have been a "
        "symptom of the abrupt discriminator switch, not a real capacity win.</b> "
        "Under the old recipe, going from 2 to 6 residual blocks at the token "
        "grid improved the CNN on every per-image metric of both outputs — "
        "+0.18 dB on colour, +0.27 dB on depth — and its rFID on both. Ramping "
        "the discriminator on over 2 500 steps instead of switching it on in "
        "one step changes the colour half of that story: bottleneck vs "
        "from-scratch colour PSNR is now <b>17.34 vs 17.32</b>, a +0.02 dB gap "
        "that sits well inside the ±0.11 dB standard error, and rFID moves the "
        "wrong way — 43.4 → 46.8. Depth is unchanged in kind: PSNR still gains "
        "<b>+0.26 dB</b> (23.33 → 23.59), LPIPS still improves (0.186 → 0.173), "
        "and rFID still improves (44.3 → 40.3), all close to what the old "
        "recipe showed. The split makes sense once you notice depth carries no "
        "adversarial term at all — it is supervised with L1 and a gradient "
        "loss only, never the discriminator — so this arm's depth capacity "
        "story was never entangled with the GAN switch, and did not change "
        "when the switch got gentler. Read together with the frozen-trunk "
        "result above, the two say the same thing at different volumes: part "
        "of what looked like an architecture effect on colour under the old "
        "recipe was really an artefact of how violently the adversarial phase "
        "disrupted whichever decoder had the least slack to absorb it, and it "
        "shrinks or reverses once that phase stops being violent.", BODY))
    S.append(Paragraph(
        "<b>Depth comes out of the colour latent essentially for free.</b> Three "
        "of the four trained arms <i>beat</i> the baseline's depth number — 24.14, "
        "23.59 and 23.33 dB against 22.83 — while solving the strictly harder "
        "problem of never "
        "seeing a depth map at all. SSIM is 0.88 against the baseline's 0.84. "
        "One control is worth naming, because the figures make it obvious: the "
        "baseline tints its depth output, having been handed a grey image and "
        "being an ImageNet decoder that expects colour. Scoring every arm in "
        "greyscale instead removes that penalty and lifts the baseline to "
        "23.01 dB — still behind all three, so the result is not an "
        "artefact of the colour cast. "
        "This is the load-bearing result of the section: the geometry is already "
        "in the frozen DINOv2 features, and a decoder head costing nothing extra "
        "at the encoder can read it out. Stage 2 therefore inherits an unchanged "
        "RGB latent and gets depth for free.", BODY))
    S.append(Paragraph(
        "<b>The distributional metrics move together with per-image quality "
        "once the discriminator switch is ramped in.</b> Under the old "
        "instant-switch recipe, KID and rFID were worse for every trained arm "
        "than for the untrained baseline on colour, and the ordering tracked "
        "how far each arm's weights had moved from ImageNet rather than how "
        "good the reconstructions looked — the frozen-trunk ViT, which barely "
        "trained, had the best distributional score of the four. Ramping the "
        "discriminator on over 2 500 steps instead of switching it on in one "
        "step breaks that pattern. Colour rFID drops for every re-scored arm — "
        "conv-scratch 54.6 → 43.4, conv-bottleneck 52.2 → 46.8, the full "
        "fine-tune 46.2 → <b>36.1</b> — and the full fine-tune's rFID now beats "
        "the untrained baseline's 40.6 outright, something no arm managed "
        "under the old recipe; colour KID tells the same story (0.0215 → "
        "0.0161, also under the baseline's 0.0174). The reading is mechanical: "
        "an instant switch does not just cost pixel fidelity for one "
        "validation interval, it also knocks the decoder into a transient, "
        "statistically unrealistic state that Inception features register as "
        "bad rFID independent of how fast PSNR recovers. Giving the "
        "adversarial gradient 2 500 steps to phase in lets it do the job it is "
        "meant to do — pull the output distribution toward real images — "
        "instead of mostly registering as a shock. The frozen-trunk ViT was "
        "not re-run under the ramp and is left at its old 42.6, so it is no "
        "longer the best distributional score among the trained arms; the two "
        "CNN arms still trail the baseline, so a from-scratch decoder in this "
        "data regime has not fully closed the distributional gap even with "
        "the gentler schedule — rank those two by the per-image metrics. And on "
        "depth the baseline had the answer in its input: it can copy sharp leaf "
        "boundaries straight through, whereas the trained arms must invent "
        "plausible geometry and do so smoothly. That is the same fact behind the "
        "depth LPIPS column, where the baseline's 0.140 beats every trained arm — "
        "a smooth depth map can be geometrically more accurate, which PSNR and "
        "SSIM reward, while still looking less crisp, which LPIPS and KID "
        "punish. The panels in §2.2 show exactly this. Which of the two you "
        "prefer depends on the downstream use, and for feeding a detector we want "
        "the geometry.", BODY))

    S.append(Spacer(1, 6))
    S.append(RLImage(str(figs["stage1_curves"]), width=W, height=W * 0.493))
    S.append(Paragraph(
        "Validation PSNR through training; solid is the stronger arm of each "
        "family, now five curves rather than four (the joint-critic arm gets "
        "its own third colour, since it is not paired against anything in "
        "this figure — its comparison is against the full fine-tune, in "
        "§2.3). The frozen-trunk ViT is the one arm still on the original "
        "recipe: it climbs until the adversarial loss switches on at step "
        "10 000 in one step, drops for one validation interval, then recovers — "
        "the expected trade of pixel fidelity for texture, and the reason it is "
        "the second-best arm on colour right up to that step. The other four "
        "ramp the same loss in over steps 10 000-12 500 instead, and the dip is "
        "correspondingly shallower and slower rather than a single-interval "
        "drop. Depth generally climbs past its pre-GAN peak while colour does "
        "not quite return to it, for both schedules. Test numbers in the tables "
        "exceed the final points here because they are measured on the EMA "
        "weights, which absorb less of the adversarial jitter.", CAP))

    S.append(PageBreak())
    S.append(Paragraph("2.2 Side-by-side reconstructions", H2))
    S.append(Paragraph(
        "Three arms pictured here, not four: the untrained baseline and the "
        "frozen-trunk ViT are not re-scored under the ramped schedule in this "
        "checkout, so their reconstruction images are not available to place "
        "beside the others (their §1/§2.1 numbers are unaffected and still "
        "shown in the tables above). §1.1 and §1.2's baseline examples are "
        "likewise omitted this pass.", CAP))
    S.append(Spacer(1, 4))
    S.append(RLImage(str(figs["cmp_rgb"]), width=W, height=W * 0.565))
    S.append(Paragraph(
        "Colour, per-panel PSNR beneath. Light tint marks the weaker arm of "
        "the CNN family (conv-scratch vs. the deeper-bottleneck variant); §1 "
        "reports the baseline's own green-cast artefact from the numbers "
        "alone, since its reconstruction is not pictured here.", CAP))
    S.append(Spacer(1, 8))
    S.append(RLImage(str(figs["cmp_depth"]), width=W, height=W * 0.565))
    S.append(Paragraph(
        "Depth, predicted from the colour image alone (no arm here ever sees "
        "a depth map). All three beat the baseline's autoencoded depth number "
        "on PSNR/SSIM — see §2.1 — while producing visibly smoother surfaces, "
        "right about where the geometry is, vaguer about texture than the "
        "baseline's copied-through blade detail.", CAP))
    S.append(Spacer(1, 10))
    S.append(RLImage(str(figs["seams"]), width=W, height=W * 0.308))
    S.append(Paragraph(
        "The same depth map, one 160 px crop enlarged. The ViT decoder rebuilds "
        "each 16 px patch semi-independently, so its output can carry a seam at "
        "the token stride; a convolutional upsampler has no such stride to leave "
        "a mark at. The seam ratio beneath each panel is the mean brightness step "
        "across patch boundaries divided by the mean step everywhere else, over "
        "the whole test split — 1.00 means no seam. Not pictured: the "
        "frozen-trunk ViT, whose seam ratio is the largest of any arm at "
        "<b>3.74</b> (§2.1) — its reconstruction images are not available this "
        "pass. Of the two shown, the full fine-tune tiles far less than that "
        "at 2.23, and the CNN is seam-free at 1.02 against ground truth's "
        "own 1.05; §2.3 compares the full fine-tune's 2.23 against the joint "
        "critic's own reduction of it.", CAP))

    # ------------------------------------------------------ 2.3 joint critic
    S.append(PageBreak())
    S.append(Paragraph("2.3 Does the critic need to see depth too?", H2))
    S.append(Paragraph(
        "<b>The question.</b> The full fine-tune's discriminator judges only "
        "the RGB output — depth rides along, supervised by L1 and a gradient "
        "term, but nothing ever tells the adversarial phase whether an edge in "
        "colour lines up with an edge in depth. A joint critic that scores the "
        "concatenated 4-channel output can name that failure directly: an RGB "
        "leaf edge with no depth discontinuity under it is a defect only a "
        "critic seeing both channels can penalise. This arm is otherwise "
        "identical to the full fine-tune — same architecture, same "
        "disc_ramp_frac=0.125 schedule, same 20 000 steps — with disc_depth "
        "switched on so the discriminator's stem takes 4 channels instead of "
        "3.", BODY))
    head = ["", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "KID ↓", "rFID ↓"]
    jd = R["vit-jointdisc"]
    ft = R["vit-finetuned"]
    S.append(Spacer(1, 6))
    S.append(table([head, metric_row("Full fine-tune, RGB critic", ft["rgb"]),
                    metric_row("+ joint RGB+D critic", jd["rgb"])],
                   widths, highlight=[(5, 1)]))
    S.append(Spacer(1, 6))
    S.append(table([head, metric_row("Full fine-tune, RGB critic", ft["depth"]),
                    metric_row("+ joint RGB+D critic", jd["depth"])],
                   widths, highlight=[(5, 1)]))
    S.append(Paragraph(
        "<b>Colour is a wash; depth texture is where the joint critic earns "
        "its keep, at the cost of depth's distributional metrics.</b> On "
        "colour, PSNR and SSIM tick up (18.95 → 19.04, 0.561 → 0.564) while "
        "LPIPS, KID and rFID all tick very slightly down (0.155 → 0.158, "
        "0.0161 → 0.0168, 36.1 → 38.6) — five small, mixed-sign moves on a "
        "346-image split, none of them the point of this ablation. Depth is "
        "where the design intent shows up: LPIPS improves <b>0.227 → 0.195</b>, "
        "a 14% relative drop, and the patch-seam ratio — the same measurement "
        "as §2.2 — falls from "
        "<b>2.23 to 1.96</b>, so the depth output tiles measurably less at the "
        "token grid despite depth never being scored by the RGB-only critic's "
        "predecessor. Both readings are consistent with the mechanism: judging "
        "RGB and depth together penalises exactly the kind of "
        "patch-independent artefact that shows up as both a LPIPS penalty and "
        "a seam. The cost is on depth's distributional side — KID 0.0371 → "
        "0.0442, rFID 48.1 → 52.9, and SSIM slips 0.885 → 0.872. A critic "
        "pushing depth toward sharper, more RGB-consistent edges moves it "
        "further from the smooth, low-frequency depth maps LPIPS-blind metrics "
        "reward, which is the same trade-off §2.1 describes between the "
        "baseline's smooth autoencoded depth and every trained arm's sharper "
        "predicted depth, replayed one level down. Whether that trade is worth "
        "taking depends on what depth is for: if downstream use reads geometry "
        "off patch-scale edges (rows, plant boundaries), the joint critic's "
        "LPIPS and seam gains matter more than its rFID cost; if it feeds a "
        "smooth mean-depth estimate, the RGB-only critic is the safer "
        "default.", BODY))
    S.append(Spacer(1, 10))
    S.append(RLImage(str(figs["seams_jointdisc"]), width=W, height=W * 0.34))
    S.append(Paragraph(
        "Same crop and same seam-ratio measurement as §2.2. The joint critic's "
        "depth output tiles less than the RGB-only critic's — 1.96 against "
        "2.23 — despite the RGB-only critic never scoring depth at all.", CAP))

    # ------------------------------------------------------ 3. detection
    S.append(PageBreak())
    S.append(Paragraph("3. Few-shot pineapple detection", H2))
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
    S.append(Paragraph("3.1 Results", H2))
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
    S.append(Paragraph("3.2 Detection examples", H2))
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
    stage1 = json.loads(Path("reports/stage1_decoders.json").read_text())

    def need(path):
        return args.force or not path.exists()

    figs = {}
    print("figures:")
    baseline_available = Path("exports/recon_rgb/RAE-pretrained-bs8-bf16").exists()
    for kind in ("rgb", "depth"):
        pth = figdir / f"recon_{kind}.png"
        if not baseline_available:
            figs[f"recon_{kind}"] = None
            print(f"  {pth}  (skipped: no baseline exports in this checkout)")
            continue
        if need(pth):
            fig_reconstruction(kind, pth)
        figs[f"recon_{kind}"] = pth
        print(f"  {pth}{'' if need(pth) else '  (cached)'}")
    for kind in ("rgb", "depth"):
        pth = figdir / f"decoder_cmp_{kind}.png"
        if need(pth):
            fig_decoder_comparison(kind, pth)
        figs[f"cmp_{kind}"] = pth
        print(f"  {pth}{'' if need(pth) else '  (cached)'}")
    pth = figdir / "stage1_curves.png"
    fig_stage1_curves(pth)                  # cheap, always refresh
    figs["stage1_curves"] = pth
    print(f"  {pth}")
    pth = figdir / "patch_seams.png"
    if need(pth):
        fig_patch_seams(pth, SEAM_ARMS_2_2,
                        "Depth, 160 px crop enlarged — the ViT decoder's 16 px token grid")
    figs["seams"] = pth
    print(f"  {pth}")
    pth = figdir / "patch_seams_jointdisc.png"
    if need(pth):
        fig_patch_seams(pth, SEAM_ARMS_2_3,
                        "Depth, 160 px crop enlarged — RGB-only vs. joint RGB+D critic")
    figs["seams_jointdisc"] = pth
    print(f"  {pth}")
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

    build_pdf(args.out, figs, recon, det, stage1)
    print(f"\nwrote {args.out}  ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
