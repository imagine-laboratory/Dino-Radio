"""Build a literature-review baseline PDF for the joint RGB-D, frozen-encoder
decoding approach used in configs/stage1_vit_jointdisc.yaml.

Static content -- no data dependencies, no torch. Re-run any time to pick up
edits to the text below:

    python scripts/build_lit_review.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

INK, INK2, MUTED = "#0b0b0b", "#3a3a38", "#6f6d66"
ACCENT, GRID, SURFACE = "#2a78d6", "#dedcd5", "#fcfcfb"
GOOD, GAP = "#1baf7a", "#c24b3f"

TITLE = ParagraphStyle("TITLE", fontName="Helvetica-Bold", fontSize=18,
                        leading=22, textColor=INK, spaceAfter=4)
SUB = ParagraphStyle("SUB", fontName="Helvetica", fontSize=10.5, leading=14,
                      textColor=MUTED, spaceAfter=16)
H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=13, leading=16,
                     textColor=INK, spaceBefore=18, spaceAfter=6)
H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                     textColor=ACCENT, spaceBefore=10, spaceAfter=3)
BODY = ParagraphStyle("BODY", fontName="Helvetica", fontSize=9.3, leading=13.2,
                       textColor=INK, spaceAfter=7, alignment=4)
CAP = ParagraphStyle("CAP", fontName="Helvetica-Oblique", fontSize=8.2,
                      leading=11, textColor=MUTED, spaceAfter=10)
CELL = ParagraphStyle("CELL", fontName="Helvetica", fontSize=8, leading=10.5,
                       textColor=INK)
CELL_H = ParagraphStyle("CELL_H", fontName="Helvetica-Bold", fontSize=8,
                         leading=10.5, textColor="white")
REF = ParagraphStyle("REF", fontName="Helvetica", fontSize=8.6, leading=13,
                      textColor=INK, spaceAfter=8, leftIndent=14, firstLineIndent=-14)

W = LETTER[0] - 1.4 * inch


def table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(GRID)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK2))]
    t.setStyle(TableStyle(style))
    return t


def p(text, style=BODY):
    return Paragraph(text, style)


def build(out: Path) -> None:
    doc = SimpleDocTemplate(str(out), pagesize=LETTER,
                             leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                             topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                             title="Literature review baseline")
    S = []

    # ------------------------------------------------------------- header
    S.append(p("Literature review baseline", TITLE))
    S.append(p(
        "Frozen-encoder, RGB-only, joint RGB-D generative decoding &mdash; "
        "positioning notes for <font face='Courier'>configs/stage1_vit_jointdisc.yaml</font>",
        SUB))
    S.append(p(
        "<b>The approach under review.</b> A DINOv2 encoder, frozen and never "
        "shown a depth map at any point (pretraining or fine-tuning), feeds a "
        "trained RAE-style ViT decoder that emits RGB <i>and</i> depth jointly "
        "from a single latent, given only an RGB image as input. Training adds "
        "a single 4-channel PatchGAN critic that scores the concatenated RGB+D "
        "output, so cross-modal disagreement &mdash; a colour edge with no "
        "depth discontinuity under it &mdash; is an explicit, differentiable "
        "training signal rather than something hoped for from the shared "
        "trunk. Two claims compose to make this work: (1) a frozen, "
        "self-supervised, RGB-only representation already carries enough "
        "geometric information to decode a modality it never encoded, and (2) "
        "a single joint critic is an effective way to bind two jointly-decoded "
        "modalities to each other rather than judging each in isolation.", BODY))
    S.append(p(
        "This note groups the closest prior work by which of those two claims "
        "it bears on, marks precisely where each one diverges from this setup, "
        "and ends with a prioritised list of what to benchmark against if this "
        "is scaled past the current ~4,900-frame single-domain dataset.", BODY))

    # ------------------------------------------------------------- A
    S.append(p("A. Frozen self-supervised encoders and geometric awareness", H1))
    S.append(p(
        "The evidence that claim (1) is plausible at all &mdash; that a "
        "frozen, RGB-only, self-supervised backbone encodes usable depth "
        "information without ever being trained on depth.", CAP))

    S.append(p("Oquab et al., <i>DINOv2: Learning Robust Visual Features "
               "without Supervision</i>, arXiv 2304.07193, 2023", H2))
    S.append(p(
        "Reports a <b>linear probe</b> on frozen DINOv2 patch features scoring "
        "competitively on NYU-Depth-v2 and KITTI monocular depth benchmarks. "
        "This is the direct precedent for \"frozen RGB-only features already "
        "carry depth\" &mdash; and the encoder this project's decoder sits on "
        "top of. <b>Diverges:</b> a linear probe is a single trained layer "
        "producing depth alone; there is no RGB reconstruction happening "
        "alongside it, no generative decoder, and no adversarial signal of "
        "any kind.", BODY))

    S.append(p("El Banani et al., <i>Probing the 3D Awareness of Visual "
               "Foundation Models</i>, CVPR 2024", H2))
    S.append(p(
        "Systematises the question across backbones (DINO, DINOv2, CLIP, MAE, "
        "&hellip;), probing frozen features for depth, multiview "
        "correspondence, and cross-view surface consistency. Establishes that "
        "3D-awareness varies a lot by pretraining objective and is not "
        "guaranteed even in strong 2D backbones. <b>Diverges:</b> still a "
        "probing methodology &mdash; task-specific heads on frozen features, "
        "evaluated per-task, not a shared generative decoder producing "
        "multiple modalities under one joint objective.", BODY))

    # ------------------------------------------------------------- B
    S.append(p("B. Joint multimodal generative modelling", H1))
    S.append(p(
        "Prior work that generates RGB and a second modality <i>together</i> "
        "from one model &mdash; evidence for the idea that a shared "
        "decoder/latent can carry multiple modalities, though none of it "
        "starts from a frozen encoder that only ever sees RGB.", CAP))

    S.append(p("Stan et al., <i>LDM3D: Latent Diffusion Model for 3D</i>, "
               "arXiv 2305.10853, 2023 (Intel Labs)", H2))
    S.append(p(
        "Fine-tunes Stable Diffusion's KL-VAE to jointly encode/decode "
        "RGB+depth, packing depth into extra channels of the same latent, "
        "then diffuses in that joint space. Closest existing precedent for "
        "\"RGB and depth share one latent, one decoder.\" <b>Diverges:</b> "
        "the VAE <i>encoder</i> is trained on paired RGB-D data &mdash; it "
        "sees and learns to encode depth. Nothing here is frozen, and no "
        "component is ever restricted to RGB-only input.", BODY))

    S.append(p("Kwon et al., <i>JointDiT: Enhancing RGB-Depth Joint Modeling "
               "with Diffusion Transformers</i>, arXiv 2505.00482, 2025", H2))
    S.append(p(
        "A diffusion transformer trained to jointly model the RGB/depth "
        "distribution, with per-modality noise-level scheduling so the same "
        "model covers joint generation, RGB-conditioned depth estimation, and "
        "depth-conditioned image generation. <b>Diverges:</b> like LDM3D, "
        "training exposes the backbone to depth directly (as a noised "
        "modality in the joint diffusion objective) &mdash; there is no "
        "frozen, depth-blind encoder anywhere in the pipeline.", BODY))

    S.append(p("Mizrahi et al., <i>4M: Massively Multimodal Masked "
               "Modeling</i>, NeurIPS 2023", H2))
    S.append(p(
        "Trains one any-to-any transformer across many modalities (RGB, "
        "depth, semantic segmentation, edges, &hellip;) end-to-end via masked "
        "modelling, so any subset of modalities can condition generation of "
        "any other subset. The scale-up path this project's premise "
        "gestures toward, in architecture terms. <b>Diverges:</b> the whole "
        "network is trained jointly on multimodal data from the start &mdash; "
        "the opposite of freezing an RGB-only encoder and asking what it can "
        "be made to emit.", BODY))

    S.append(PageBreak())

    # ------------------------------------------------------------- C
    S.append(p("C. Cross-modal / cross-task consistency mechanisms", H1))
    S.append(p(
        "Evidence and mechanisms for claim (2) &mdash; that explicitly "
        "penalising disagreement between jointly-produced outputs is worth "
        "doing, and how prior work has implemented that.", CAP))

    S.append(p("Zamir et al., <i>Robust Learning Through Cross-Task "
               "Consistency</i>, CVPR 2020 (Best Paper nominee)", H2))
    S.append(p(
        "Names precisely the failure mode this project's joint critic "
        "targets &mdash; predictions for different tasks (depth, normals, "
        "&hellip;) that are individually plausible but mutually "
        "inconsistent &mdash; and proposes enforcing <i>inference-path "
        "invariance</i> over a task graph as a general-purpose fix, shown to "
        "improve accuracy, OOD generalisation, and sample efficiency. "
        "<b>Diverges:</b> separate task-specific networks connected by "
        "consistency losses computed via cross-task inference paths, not one "
        "shared decoder with one adversarial critic scoring a concatenated "
        "multi-channel output.", BODY))

    S.append(p("Zhu et al., <i>Consistent Multimodal Generation via a "
               "Unified GAN Framework</i>, WACV 2024", H2))
    S.append(p(
        "The closest architectural precedent found for a joint discriminator: "
        "a StyleGAN3 generator with a shared backbone and per-modality "
        "branches (RGB/depth/normal), trained with per-modality fidelity "
        "discriminators <i>plus</i> a separate cross-modality consistency "
        "discriminator, evaluated on Stanford2D3D. <b>Diverges on two "
        "counts:</b> generation is unconditional (from a latent code, not a "
        "real RGB image through an encoder), and consistency is enforced by "
        "an <i>additional</i> discriminator alongside the fidelity ones, "
        "rather than by merging fidelity and consistency into the single "
        "4-channel critic this project uses.", BODY))

    # ------------------------------------------------------------- D
    S.append(p("D. Base architecture", H1))
    S.append(p("Zheng, Ma, Tong &amp; Xie, <i>Diffusion Transformers with "
               "Representation Autoencoders</i>, arXiv 2510.11690, 2025", H2))
    S.append(p(
        "The RAE recipe this project fine-tunes: a frozen pretrained "
        "representation encoder (DINOv2-B here) paired with a trained ViT-XL "
        "decoder, replacing a standard VAE for diffusion-model latents, with "
        "reconstruction quality (rFID) beating SD-VAE at a fraction of the "
        "compute. In its original form the decoder reconstructs <b>RGB "
        "only</b> &mdash; the depth channel, the joint critic, and the "
        "RGB-only-input constraint discussed here are extensions on top of "
        "this base, not part of the original recipe.", BODY))

    # ------------------------------------------------------------- gap table
    S.append(PageBreak())
    S.append(p("Where this approach sits", H1))
    S.append(p(
        "Four questions separate the work above from "
        "<font face='Courier'>stage1_vit_jointdisc.yaml</font>. No prior work "
        "found answers yes to all four at once.", CAP))

    def cell(text, header=False):
        return Paragraph(text, CELL_H if header else CELL)

    rows = [
        [cell("Work", True), cell("Encoder frozen &amp; RGB-only?", True),
         cell("Generative decoder\n(not a probe)?", True),
         cell("Depth never seen\nby the encoder?", True),
         cell("Joint / cross-modal\ncritic?", True)],
        [cell("This work"), cell("Yes"), cell("Yes"), cell("Yes"), cell("Yes, merged")],
        [cell("DINOv2 (probe)"), cell("Yes"), cell("No &mdash; linear"), cell("Yes"), cell("No")],
        [cell("El Banani et al."), cell("Yes"), cell("No &mdash; probes"), cell("Yes"), cell("No")],
        [cell("LDM3D"), cell("No"), cell("Yes"), cell("No"), cell("No")],
        [cell("JointDiT"), cell("No"), cell("Yes"), cell("No"), cell("No")],
        [cell("4M"), cell("No"), cell("Yes"), cell("No"), cell("No")],
        [cell("Zamir et al. (X-TC)"), cell("No &mdash; separate nets"), cell("Task heads"),
         cell("N/A"), cell("Yes, via consistency loss")],
        [cell("Zhu et al. (Unified GAN)"), cell("No &mdash; unconditional gen."),
         cell("Yes"), cell("N/A"), cell("Yes, but separate disc.")],
    ]
    widths = [W * 0.20, W * 0.22, W * 0.19, W * 0.18, W * 0.21]
    S.append(table(rows, widths))
    S.append(Spacer(1, 6))
    S.append(p(
        "Reading the table: the DINOv2-adjacent rows (probing work) satisfy "
        "the encoder constraint but aren't generative; the generative-model "
        "rows (LDM3D, JointDiT, 4M) satisfy the joint-decoding claim but none "
        "keep the encoder frozen and RGB-only; the consistency-mechanism rows "
        "(Zamir, Zhu) satisfy the joint-critic claim but neither pairs it "
        "with a frozen, depth-blind encoder taking a real RGB image as input.", BODY))

    # ------------------------------------------------------------- recs
    S.append(PageBreak())
    S.append(p("What to benchmark against at larger scale", H1))
    S.append(p(
        "Priority order if this moves off the pineapple dataset onto "
        "something bigger and more general.", CAP))

    S.append(p("Tier 1 &mdash; controlled ablation, same backbone (do this first)", H2))
    S.append(p(
        "<b>DINOv2 linear probe on depth (Oquab et al.)</b>, reproduced on "
        "whatever larger dataset is chosen. Same frozen features, same input "
        "constraint &mdash; the only variable is \"linear probe\" vs \"full "
        "generative decoder with joint critic.\" This is the fairest and "
        "cheapest comparison available: it isolates exactly the thing this "
        "project's report already found on the small dataset (\"depth comes "
        "out of the colour latent essentially for free\") and tests whether "
        "that holds, and whether the joint critic buys anything over the "
        "probe, at scale. No other comparison in this note controls for as "
        "much.", BODY))

    S.append(p("Tier 2 &mdash; architecture-family comparisons", H2))
    S.append(p(
        "<b>Zhu et al., Unified GAN Framework</b>, evaluated on its own "
        "benchmark, <b>Stanford2D3D</b> (indoor RGB+depth+normal panoramas). "
        "This is the closest existing joint-discriminator design; running on "
        "the same dataset they report on makes the comparison direct rather "
        "than cross-dataset-adjusted. It also tests a specific design "
        "choice this project makes differently &mdash; one merged 4-channel "
        "critic vs. their fidelity-plus-consistency pair &mdash; as an "
        "ablation in its own right, not just a baseline number.", BODY))
    S.append(p(
        "<b>LDM3D</b>, as a joint-latent reference point rather than a "
        "head-to-head target: it answers \"how good is RGB+D reconstruction "
        "when the encoder is allowed to see depth,\" which upper-bounds what "
        "a depth-blind frozen encoder could plausibly reach on the same "
        "data.", BODY))

    S.append(p("Tier 3 &mdash; calibration only, not a fair fight", H2))
    S.append(p(
        "Dedicated monocular depth SOTA (Depth Anything v2, Marigold, "
        "Metric3D) trained on millions of diverse RGB-D pairs. Useful purely "
        "as a ceiling to know how far off absolute metric accuracy is "
        "&mdash; not something to report a loss against, since neither the "
        "data scale nor the training objective match. If metric accuracy "
        "(AbsRel, RMSE, &delta;&lt;1.25) is ever reported at all, report it "
        "next to this ceiling rather than presenting it as competitive.", BODY))

    S.append(p("Suggested datasets for the scale-up itself", H2))
    S.append(p(
        "<b>Stanford2D3D</b> buys a direct comparison against Zhu et al. for "
        "free. <b>NYU-Depth-v2</b> buys direct comparison against the DINOv2 "
        "linear-probe numbers, the most-cited monocular depth benchmark, and "
        "the dataset El Banani et al. also probe against. <b>Hypersim</b> or "
        "<b>ScanNet</b> are reasonable next steps if a larger, more diverse "
        "indoor set is needed once the small-scale ablations above are done.", BODY))

    # ------------------------------------------------------------- refs
    S.append(PageBreak())
    S.append(p("References", H1))
    refs = [
        ("Oquab, M. et al.", "DINOv2: Learning Robust Visual Features without "
         "Supervision.", "arXiv:2304.07193, 2023.",
         "https://arxiv.org/abs/2304.07193"),
        ("El Banani, M. et al.", "Probing the 3D Awareness of Visual "
         "Foundation Models.", "CVPR 2024.",
         "https://openaccess.thecvf.com/content/CVPR2024/papers/Banani_Probing_the_3D_Awareness_of_Visual_Foundation_Models_CVPR_2024_paper.pdf"),
        ("Stan, G. B. M. et al.", "LDM3D: Latent Diffusion Model for 3D.",
         "arXiv:2305.10853, 2023.", "https://arxiv.org/abs/2305.10853"),
        ("Kwon, B.-K. et al.", "JointDiT: Enhancing RGB-Depth Joint Modeling "
         "with Diffusion Transformers.", "arXiv:2505.00482, 2025.",
         "https://arxiv.org/abs/2505.00482"),
        ("Mizrahi, D. et al.", "4M: Massively Multimodal Masked Modeling.",
         "NeurIPS 2023.", "https://arxiv.org/abs/2312.06647"),
        ("Zamir, A. et al.", "Robust Learning Through Cross-Task "
         "Consistency.", "CVPR 2020 (Best Paper nominee).",
         "https://openaccess.thecvf.com/content_CVPR_2020/html/Zamir_Robust_Learning_Through_Cross-Task_Consistency_CVPR_2020_paper.html"),
        ("Zhu, Z. et al.", "Consistent Multimodal Generation via a Unified "
         "GAN Framework.", "WACV 2024.", "https://arxiv.org/abs/2307.01425"),
        ("Zheng, B., Ma, N., Tong, S., Xie, S.", "Diffusion Transformers "
         "with Representation Autoencoders.", "arXiv:2510.11690, 2025.",
         "https://arxiv.org/abs/2510.11690"),
    ]
    for authors, title, venue, url in refs:
        S.append(p(f"<b>{authors}</b> {title} <i>{venue}</i> "
                   f"<link href='{url}' color='#2a78d6'>{url}</link>", REF))

    doc.build(S)


if __name__ == "__main__":
    out = Path("reports/literature_review.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    build(out)
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.2f} MB)")
