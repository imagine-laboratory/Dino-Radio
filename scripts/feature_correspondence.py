"""How much do RADIO's backbone features and its SigLIP-adaptor latent agree?

`tab:text` compares a caption-derived prototype against a labelled-patch one,
but the two necessarily live in different spaces: the text prototype only makes
sense in the SigLIP-adaptor latent (1152-d, aligned to SigLIP's text encoder),
while every other result uses the raw backbone (768-d, teacher-agnostic). That
caption says the comparison "bounds what captions can do rather than isolating
the prototype source". This script quantifies how big that confound actually is.

Four measures, cheapest first:

`cka`         Linear centred-kernel alignment between the two patch-feature
              matrices. Dimension-agnostic (that is the point -- 768 vs 1152),
              invariant to rotation and isotropic scaling, 1.0 = the same
              representation up to those. Computed exactly from cross-covariance
              rather than sampled Gram matrices.

`knn`         For a sample of patches, the overlap between their k nearest
              neighbours under cosine in each space. CKA is a global statistic;
              this asks the local question the detector actually depends on,
              since a prototype is nothing but a direction in a cosine
              neighbourhood.

`score_corr`  Build the *same* labelled prototype in both spaces from the same
              support images, score every validation patch, and correlate the
              two score maps. This is correspondence measured in the only
              currency that matters here: what the detector sees.

`f1_control`  The decisive one. Run the ordinary labelled-patch detector inside
              the SigLIP-adaptor space and report F1. Placed beside the backbone
              number and the text-prototype number, it splits the text arm's
              deficit into "the feature space is worse for this task" and "a
              caption is a worse prototype than labelled patches".

    python scripts/feature_correspondence.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (area_to_core, evaluate, patch_labels,  # noqa: E402
                                       pick_threshold, pyramid_prototype)
from scripts.fewshot_multiseed import ci95, wilcoxon_p  # noqa: E402

BACKBONE = Path("data/cache/fewshot_512_radio.pt")
SIGLIP = Path("data/cache/fewshot_512_radio_siglip.pt")


def linear_cka(X: np.ndarray, Y: np.ndarray, chunk: int = 200_000) -> float:
    """Exact linear CKA between (N, d1) and (N, d2), streamed in chunks.

    Uses the cross-covariance form
        CKA = ||Yc^T Xc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)
    which is algebraically identical to the Gram-matrix definition but costs
    O(N d1 d2) time and O(d1 d2) memory instead of O(N^2).
    """
    n = len(X)
    d1, d2 = X.shape[1], Y.shape[1]
    sx = np.zeros(d1, np.float64); sy = np.zeros(d2, np.float64)
    xx = np.zeros((d1, d1), np.float64)
    yy = np.zeros((d2, d2), np.float64)
    yx = np.zeros((d2, d1), np.float64)
    for i in range(0, n, chunk):
        a = X[i:i + chunk].astype(np.float64)
        b = Y[i:i + chunk].astype(np.float64)
        sx += a.sum(0); sy += b.sum(0)
        xx += a.T @ a; yy += b.T @ b; yx += b.T @ a
    mx, my = sx / n, sy / n
    xx -= n * np.outer(mx, mx)
    yy -= n * np.outer(my, my)
    yx -= n * np.outer(my, mx)
    return float((yx ** 2).sum() /
                 (np.sqrt((xx ** 2).sum()) * np.sqrt((yy ** 2).sum()) + 1e-12))


def knn_overlap(A, B, n_query=2000, n_ref=40000, ks=(10, 50), seed=0):
    """Mean fraction of shared k-nearest neighbours between two spaces."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(A), n_ref + n_query, replace=False)
    q, r = idx[:n_query], idx[n_query:]

    def top(M, k):
        X = M[r].astype(np.float32)
        Q = M[q].astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
        return np.argpartition(-(Q @ X.T), k, axis=1)[:, :k]

    out = {}
    for k in ks:
        ta, tb = top(A, k), top(B, k)
        out[k] = float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ta, tb)]))
    return out


def _labels(btr, grid, areas):
    return [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
            for a in areas]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20, 40])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--sample", type=int, default=400_000,
                    help="patches used for CKA / kNN (0 = all ~1.5M)")
    ap.add_argument("--out", type=Path, default=Path("reports/feature_correspondence.json"))
    ap.add_argument("--tex", type=Path, default=Path("paper/table_corr.tex"))
    args = ap.parse_args()

    from src.data.pineapple import PineappleH5

    bb = torch.load(BACKBONE, weights_only=False)
    sg = torch.load(SIGLIP, weights_only=False)
    grid = bb["grid"]
    assert sg["grid"] == grid and len(sg["rtr"]) == len(bb["rtr"])

    A = bb["rtr"].reshape(-1, bb["rtr"].shape[-1]).numpy()
    B = sg["rtr"].reshape(-1, sg["rtr"].shape[-1]).numpy()
    if args.sample and args.sample < len(A):
        sel = np.random.default_rng(0).choice(len(A), args.sample, replace=False)
        A, B = A[sel], B[sel]
    print(f"patches compared: {len(A):,}  ({bb['rtr'].shape[-1]}-d backbone vs "
          f"{sg['rtr'].shape[-1]}-d SigLIP adaptor)")

    cka = linear_cka(A, B)
    knn = knn_overlap(A, B)
    print(f"\nlinear CKA              {cka:.3f}")
    for k, v in knn.items():
        print(f"kNN overlap (k={k:<3d})     {v:.3f}")
    del A, B

    # ---- score-map correlation and the F1 control, sharing one seed loop
    tr = PineappleH5(args.h5, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(args.h5, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    bva = bb["bva"]
    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    lab = _labels(bb["btr"], grid, args.areas)

    def flat(t):
        return t.reshape(len(t), -1, t.shape[-1]).float().numpy()

    feats = {"backbone": (flat(bb["rtr"]), bb["rva"].reshape(-1, bb["rva"].shape[-1]).float().numpy()),
             "siglip": (flat(sg["rtr"]), sg["rva"].reshape(-1, sg["rva"].shape[-1]).float().numpy())}
    nva = len(bb["rva"])

    corr, f1 = [], {k: {s: [] for s in args.shots} for k in feats}
    for n in args.shots:
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            bl = rng.permutation(np.unique(tr_block))[:n]
            pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
            sup = [bb["btr"][i] for i in pick]
            ll = [L[pick].ravel() for L in lab]
            maps = {}
            for name, (ftr, fva) in feats.items():
                # L2-normalise per patch, exactly as `descriptors` does for RGB
                d = ftr[pick].reshape(-1, ftr.shape[-1])
                d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
                proto = pyramid_prototype(d, ll)
                if proto is None:
                    continue
                v = fva / (np.linalg.norm(fva, axis=1, keepdims=True) + 1e-9)
                thr = pick_threshold(list((d @ proto).reshape(len(pick), grid, grid)),
                                     sup, min_dist)
                q = (v @ proto).reshape(nva, grid, grid)
                maps[name] = q
                f1[name][n].append(evaluate(list(q), bva, min_dist, thr)["f1"])
            if len(maps) == 2 and n == 10:
                a, b = maps["backbone"].ravel(), maps["siglip"].ravel()
                corr.append(float(np.corrcoef(a, b)[0, 1]))
        print(f"  {n}-shot done", flush=True)

    print(f"\nscore-map correlation (10-shot, {len(corr)} seeds): "
          f"{np.mean(corr):.3f} ± {np.std(corr, ddof=1):.3f}")
    print(f"\n{'shots':>6} {'backbone F1':>16} {'SigLIP F1':>16}")
    for n in args.shots:
        a, b = np.array(f1["backbone"][n]), np.array(f1["siglip"][n])
        print(f"{n:6d} {a.mean():10.3f} ±{a.std(ddof=1):.3f} "
              f"{b.mean():10.3f} ±{b.std(ddof=1):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "n_patches": int(len(bb["rtr"].reshape(-1, 1))),
        "sampled": args.sample, "linear_cka": cka,
        "knn_overlap": {str(k): v for k, v in knn.items()},
        "score_map_corr_10shot": {"mean": float(np.mean(corr)),
                                  "sd": float(np.std(corr, ddof=1)),
                                  "n_seeds": len(corr)},
        "seeds": args.seeds, "areas": args.areas,
        "f1_labelled_prototype": {k: {str(n): {"mean": float(np.mean(v[n])),
                                               "sd": float(np.std(v[n], ddof=1)),
                                               "per_seed": [float(x) for x in v[n]]}
                                      for n in args.shots} for k, v in f1.items()},
    }, indent=2))
    # paired, since both spaces saw the identical support draw each seed
    print(f"\npaired: SigLIP-adaptor minus backbone ({args.seeds} seeds)")
    for n in args.shots:
        d = np.array(f1["siglip"][n]) - np.array(f1["backbone"][n])
        mu, h, _ = ci95(d)
        p = wilcoxon_p(d)
        ptxt = "n/a" if p is None else f"{p:.4f}"
        print(f"  {n:3d}-shot: {mu:+.4f} ±{h:.4f}  p={ptxt}  "
              f"SigLIP ahead in {(d > 0).sum()}/{len(d)}")
    rows = [
        [r"Linear CKA", f"{cka:.3f}",
         r"global representational alignment; 1.0 = identical up to rotation and scale"],
        [rf"$k$-NN overlap ($k{{=}}10$)", f"{knn[10]:.3f}",
         r"fraction of a patch's 10 nearest neighbours shared by both spaces"],
        [rf"$k$-NN overlap ($k{{=}}50$)", f"{knn[50]:.3f}", r"the same at $k{=}50$"],
        [r"Score-map correlation", rf"{np.mean(corr):.3f} $\pm$ {np.std(corr, ddof=1):.3f}",
         r"Pearson $r$ between the two detection score maps built from the same "
         r"10 support images"],
        None,
    ]
    for n in (4, 10, 40):
        a, b = np.array(f1["backbone"][n]), np.array(f1["siglip"][n])
        d = b - a
        pv = wilcoxon_p(d)
        rows.append([rf"Detection F1, {n} support images",
                     rf"{a.mean():.3f} \textrightarrow\ \textbf{{{b.mean():.3f}}}",
                     rf"backbone \textrightarrow\ SigLIP adaptor; "
                     rf"${d.mean():+.3f}$, $p={pv:.4f}$" if pv is not None
                     else rf"backbone \textrightarrow\ SigLIP adaptor"])
    note = (r"Measured on 400\,000 patch descriptors from the annotated training "
            r"frames. The two representations are the same AM-RADIO forward pass "
            r"read out at two points: the raw backbone (768-d, teacher-agnostic) "
            r"and the SigLIP adaptor head (1152-d, aligned to SigLIP's text "
            r"encoder). They are only moderately aligned globally and agree "
            r"poorly on local neighbourhoods, yet the adaptor space is "
            r"\emph{better} for this detection task at every support size from "
            r"four upward. That matters for Table~\ref{tab:text}: the "
            r"caption-derived prototype runs in the adaptor space, so its deficit "
            r"cannot be blamed on an inferior feature space.")
    # The description column needs the full measure: as a single-column float
    # this overruns by ~75pt.
    lines = [r"\begin{table*}[t]", r"  \centering", r"  \small",
             r"  \setlength{\tabcolsep}{4pt}",
             r"  \caption{Correspondence between AM-RADIO's backbone features and "
             r"its SigLIP-adaptor latent.}",
             r"  \label{tab:corr}",
             r"  \begin{tabular}{llp{0.55\linewidth}}", r"    \toprule",
             r"    Measure & Value & \\", r"    \midrule"]
    for r in rows:
        lines.append(r"    \midrule" if r is None else "    " + " & ".join(r) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              rf"  \\[2pt] \parbox{{\linewidth}}{{\footnotesize {note}}}",
              r"\end{table*}", ""]
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text(f"% Auto-generated by scripts/feature_correspondence.py\n"
                        "% Requires: \\usepackage{booktabs}\n\n" + "\n".join(lines))
    print(f"\nwrote {args.out}\nwrote {args.tex}")


if __name__ == "__main__":
    main()
