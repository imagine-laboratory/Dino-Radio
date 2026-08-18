"""PCA(90% var) + t-SNE of crown vs background patch embeddings, per readout space.

The detector works by averaging labelled patches into a "crown" vector and a
"background" vector and scoring by the gap between them. Whether that can work
at all depends on one thing: are crown patches and background patches actually
separable in the space being used? This visualises exactly that, for every
readout space in the study.

    DINOv2-B             768-d   the baseline encoder
    RADIO backbone       768-d   the shared distilled trunk
    RADIO CLIP head     1280-d
    RADIO SigLIP head   1152-d
    RADIO DINOv2 head   1536-d
    RADIO SAM head      1280-d

Method
------
1. Take every annotated training frame and label its patches with the pipeline's
   own rule (`patch_labels`), using the middle rung of the 25/50/100 ladder as
   the canonical "crown" definition. Patches in the ambiguous ring are dropped.
2. Sample an equal number of crown and background patches.
3. L2-normalise (the detector compares by cosine, so this is the geometry it
   actually sees).
4. PCA down to however many components carry 90% of the variance -- this is a
   denoising step, and the component count is itself reported because it says
   how much of each space is actually being used.
5. t-SNE those to 2-D.

Alongside, an ROC-AUC for the prototype-margin score (cosine to the crown mean
minus cosine to the background mean) separating the two classes. That number,
unlike the picture, is comparable across panels.

Read the pictures with care: t-SNE coordinates are meaningless across panels,
and even within one panel the distances between well-separated clusters are not
quantitative. The AUC is the thing to compare; the plot shows the shape.

Caches are extracted one space at a time and deleted immediately after use, so
peak disk stays ~10 GB and nothing is left behind (--keep-cache to override).

    python scripts/proto_tsne.py
    python scripts/proto_tsne.py --mode rgb+depth --n 4000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (area_to_core, extract,  # noqa: E402
                                       patch_labels)

RADIO_ROOT = Path("/home/tico/Desktop/research/RADIO-Det/RADIO")
RADIO_VERSION = "radio_v2.5-b"
C_POS, C_NEG = "#eb6834", "#7d8b99"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

# key, label, encoder, adaptor, cache, res
SPACES = [
    ("dinov2", "DINOv2-B", "dinov2", None, "data/cache/fewshot_448.pt", 448),
    ("backbone", "RADIO backbone", "radio", None,
     "data/cache/fewshot_512_radio.pt", 512),
    ("clip", "RADIO CLIP head", "radio", "clip",
     "data/cache/fewshot_512_radio_clip.pt", 512),
    ("siglip", "RADIO SigLIP head", "radio", "siglip",
     "data/cache/fewshot_512_radio_siglip.pt", 512),
    ("dino_v2", "RADIO DINOv2 head", "radio", "dino_v2",
     "data/cache/fewshot_512_radio_dinov2.pt", 512),
    ("sam", "RADIO SAM head", "radio", "sam",
     "data/cache/fewshot_512_radio_sam.pt", 512),
]


def ensure_cache(encoder, adaptor, cache: Path, h5_path, res, batch, device) -> bool:
    if cache.exists():
        head = torch.load(cache, weights_only=False, mmap=True)
        if "dtr" in head and "dva" in head:
            return False
        del head
    from src.data.pineapple import PineappleH5

    print(f"    extracting {adaptor or encoder} ...", flush=True)
    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    va = PineappleH5(h5_path, "val", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    kw = dict(encoder=encoder, radio_root=RADIO_ROOT, radio_version=RADIO_VERSION,
              radio_adaptor=adaptor)
    rtr, dtr, btr, grid = extract(tr, tr_rows, res, batch, device, **kw)
    rva, dva, bva, _ = extract(va, va_rows, res, batch, device, **kw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rtr": rtr, "dtr": dtr, "btr": btr,
                "rva": rva, "dva": dva, "bva": bva, "grid": grid}, cache)
    return True


def sample_patches(cache: Path, mode, n_per_class, seed, area=50):
    """-> (X unit-norm float32, y in {0,1}, image index per patch, feature dim)."""
    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr, grid = b["rtr"], b["dtr"], b["btr"], b["grid"]

    lab = np.stack([patch_labels(x, grid, core=area_to_core(area)) for x in btr])
    lab = lab.reshape(-1)                       # (n_img * grid * grid,)
    pos_idx = np.nonzero(lab == 1)[0]
    neg_idx = np.nonzero(lab == 0)[0]           # the -1 ambiguous ring is dropped

    rng = np.random.default_rng(seed)
    k = min(n_per_class, len(pos_idx), len(neg_idx))
    take = np.concatenate([rng.choice(pos_idx, k, replace=False),
                           rng.choice(neg_idx, k, replace=False)])
    y = np.concatenate([np.ones(k, int), np.zeros(k, int)])

    def flat(t):
        return t.reshape(-1, t.shape[-1])

    if mode == "rgb":
        X = flat(rtr)[take].float()
    elif mode == "depth":
        X = flat(dtr)[take].float()
    else:
        a = flat(rtr)[take].float(); c = flat(dtr)[take].float()
        a = a / (a.norm(dim=1, keepdim=True) + 1e-9)
        c = c / (c.norm(dim=1, keepdim=True) + 1e-9)
        X = torch.cat([a, c], dim=1)
    X = (X / (X.norm(dim=1, keepdim=True) + 1e-9)).numpy()
    img_id = take // (grid * grid)          # which frame each sampled patch is from
    dim = int(rtr.shape[-1])
    del b, rtr, dtr
    return X, y, img_id, dim


def analyse(X, y, img_id, seed):
    """PCA to 90% variance -> t-SNE 2-D, plus the prototype-margin AUC."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import roc_auc_score

    # AUC on the FULL space, not the reduced one: this is the geometry the
    # detector actually scores in, so it should not benefit from denoising.
    pp = X[y == 1].mean(0); pp /= np.linalg.norm(pp) + 1e-9
    pn = X[y == 0].mean(0); pn /= np.linalg.norm(pn) + 1e-9
    s = X @ (pp - pn)
    auc = float(roc_auc_score(y, s))

    # How much of the spread in scores is explained by WHICH IMAGE a patch came
    # from, versus by whether it is pineapple-box or background. Computed on the
    # same patches and the same scores as the AUC above, so the four numbers in
    # a panel all describe one measurement.
    tot = float(s.var())
    imgs = np.unique(img_id)
    im_mean = np.array([s[img_id == i].mean() for i in imgs])
    im_w = np.array([(img_id == i).sum() for i in imgs])
    var_i = float(np.average((im_mean - s.mean()) ** 2, weights=im_w) / tot)
    cl_mean = np.array([s[y == 0].mean(), s[y == 1].mean()])
    cl_w = np.array([(y == 0).sum(), (y == 1).sum()])
    var_c = float(np.average((cl_mean - s.mean()) ** 2, weights=cl_w) / tot)

    p = PCA(n_components=0.90, svd_solver="full", random_state=seed).fit(X)
    Z = p.transform(X)
    n_comp = int(p.n_components_)
    emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=seed,
               max_iter=1000).fit_transform(Z.astype(np.float32))
    return emb, n_comp, auc, var_i, var_c


def draw(results, args):
    """Render the 2x3 panel grid from `results` (also used by --replot)."""
    fs = args.fs
    plt.rcParams.update({
        "font.size": fs, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.4))
    mlab = {"rgb": "RGB", "depth": "Depth", "rgb+depth": "RGB + Depth"}[args.mode]
    for ax, (key, *_rest) in zip(axes.ravel(), SPACES):
        r = results[key]
        emb = np.array(r["emb"]); y = np.array(r["y"])
        ax.scatter(emb[y == 0, 0], emb[y == 0, 1], s=1.4, c=C_NEG, alpha=0.45,
                   linewidths=0, label="background", rasterized=True)
        ax.scatter(emb[y == 1, 0], emb[y == 1, 1], s=1.4, c=C_POS, alpha=0.55,
                   linewidths=0, label="pineapple box", rasterized=True)
        # dimension on its own line: at the larger point size a single-line
        # title is wider than the panel and neighbouring titles run together
        ax.set_title(f"{r['label']}\n({r['dim']}-d)", fontsize=fs, color=INK,
                     pad=3, linespacing=1.15)
        # var(i) is ~27% in every space, so it separates nothing and is left
        # out of the panel; it is still recorded in the JSON.
        ax.text(0.03, 0.03,
                f"AUC {r['auc']:.3f}\n{r['n_comp']} PCs\n"
                f"var(c) {100 * r['var_c']:.1f}%",
                transform=ax.transAxes, fontsize=fs - 1.5, color=INK2, va="bottom")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    h = [plt.Line2D([], [], marker="o", ls="", ms=4, color=C_POS,
                    label="pineapple box patch"),
         plt.Line2D([], [], marker="o", ls="", ms=4, color=C_NEG,
                    label="background patch")]
    fig.legend(handles=h, frameon=False, fontsize=fs, labelcolor=INK2, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.035))
    if args.suptitle:
        fig.suptitle(f"{mlab} patch embeddings", fontsize=fs + 1, color=INK,
                     y=1.005)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--mode", default="rgb", choices=("rgb", "depth", "rgb+depth"))
    ap.add_argument("--n", type=int, default=3000, help="patches sampled per class")
    ap.add_argument("--area", type=float, default=50,
                    help="ladder rung (%% box area) defining a crown patch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("paper/figures/proto_tsne.pdf"))
    ap.add_argument("--json", type=Path, default=Path("reports/proto_tsne.json"))
    ap.add_argument("--fs", type=float, default=11.0,
                    help="base point size; panel titles fs, legend fs, "
                         "the per-panel annotation fs-1.5")
    ap.add_argument("--suptitle", action="store_true",
                    help="draw the figure-level title; off by default so "
                         "the explanation lives in the LaTeX caption")
    ap.add_argument("--replot", action="store_true",
                    help="re-render from the stored JSON embeddings; no "
                         "extraction, no GPU")
    args = ap.parse_args()

    if args.replot:
        d = json.loads(args.json.read_text())
        draw(d["spaces"], args)
        print(f"re-rendered {args.out} from {args.json}")
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results, t0 = {}, time.time()
    for key, label, enc, adaptor, cache, res in SPACES:
        print(f"[{label}]", flush=True)
        cache = Path(cache)
        created = ensure_cache(enc, adaptor, cache, args.h5, res, args.batch, dev)
        X, y, img_id, dim = sample_patches(cache, args.mode, args.n, args.seed,
                                           args.area)
        emb, n_comp, auc, var_i, var_c = analyse(X, y, img_id, args.seed)
        results[key] = {"label": label, "dim": dim, "n_comp": n_comp, "auc": auc,
                        "var_i": var_i, "var_c": var_c,
                        "emb": emb.tolist(), "y": y.tolist()}
        print(f"    dim {dim:5d} -> {n_comp:4d} PCs | AUC {auc:.3f} | "
              f"var(i) {100*var_i:4.1f}% var(c) {100*var_c:4.1f}% | "
              f"[{(time.time()-t0)/60:.1f} min]", flush=True)
        if created and not args.keep_cache:
            cache.unlink()
            print(f"    removed {cache}", flush=True)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"mode": args.mode, "n_per_class": args.n, "area": args.area,
         "seed": args.seed,
         # embeddings are kept so the figure can be restyled without re-extracting
         "spaces": results}, indent=2))

    draw(results, args)
    print(f"\nwrote {args.out}\nwrote {args.json}")


if __name__ == "__main__":
    main()
