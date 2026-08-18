"""Few-shot detection F1 in each of AM-RADIO's readout spaces.

RADIO is one backbone with several exits. The image is encoded once by the
98M-parameter ViT-B/16 trunk into 768-d patch tokens; each distillation adaptor
is a small MLP (10-12M parameters) that projects those same tokens into one
teacher's convention:

    backbone   768-d   the shared, teacher-agnostic trunk (all main results)
    clip      1280-d   imitates CLIP
    siglip    1152-d   imitates SigLIP        (the space `tab:text` needs)
    dino_v2   1536-d   imitates DINOv2
    sam       1280-d   imitates SAM

These are *separate* spaces, not one fused space -- the fusion lives in the
768-d trunk, and each head decompresses it back into a single teacher's
convention. No head sees anything the trunk did not already encode, so any
difference between rows is about how the representation is *shaped*, not about
extra information.

Depth maps go through the same trunk and the same head, replicated to three
channels, exactly as in the main results; `--mode` selects RGB, depth, or the
concatenation. Everything downstream -- the fixed 25/50/100% area ladder,
prototype margin, peak decoding, and the support-fitted threshold -- is
identical across rows.

    python scripts/adaptor_spaces_table.py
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
from scripts.fewshot_detection import (area_to_core, evaluate, extract,  # noqa: E402
                                       patch_labels, pick_threshold,
                                       pyramid_prototype)
from scripts.fewshot_multiseed import ci95, wilcoxon_p  # noqa: E402

RADIO_ROOT = Path("/home/tico/Desktop/research/RADIO-Det/RADIO")
RADIO_VERSION = "radio_v2.5-b"
# label, adaptor name (None = raw trunk), cache path
SPACES = [
    ("Backbone (shared trunk)", None, "data/cache/fewshot_512_radio.pt"),
    ("CLIP head", "clip", "data/cache/fewshot_512_radio_clip.pt"),
    ("SigLIP head", "siglip", "data/cache/fewshot_512_radio_siglip.pt"),
    ("DINOv2 head", "dino_v2", "data/cache/fewshot_512_radio_dinov2.pt"),
    ("SAM head", "sam", "data/cache/fewshot_512_radio_sam.pt"),
]


def ensure_cache(adaptor, cache: Path, h5_path: Path, res: int, batch: int, device):
    """Extract RGB+depth features for one readout if the cache lacks them.

    Re-extracts when an older RGB-only cache is found, so switching this table
    to RGB+Depth does not silently score a stale file.
    """
    if cache.exists():
        head = torch.load(cache, weights_only=False, mmap=True)
        if "dtr" in head and "dva" in head:
            return
        print(f"  {cache} is RGB-only; re-extracting with depth", flush=True)
        del head
    from src.data.pineapple import PineappleH5

    print(f"  extracting {adaptor or 'backbone'} -> {cache}", flush=True)
    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    va = PineappleH5(h5_path, "val", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    kw = dict(encoder="radio", radio_root=RADIO_ROOT, radio_version=RADIO_VERSION,
              radio_adaptor=adaptor)
    rtr, dtr, btr, grid = extract(tr, tr_rows, res, batch, device, **kw)
    rva, dva, bva, _ = extract(va, va_rows, res, batch, device, **kw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rtr": rtr, "dtr": dtr, "btr": btr,
                "rva": rva, "dva": dva, "bva": bva, "grid": grid}, cache)


def _descriptor(rgb_t, depth_t, mode, idx=None):
    """(N, G, G, C) fp16 -> (N*G*G, C or 2C) float32, L2-normalised.

    Built only for the images actually needed (`idx`), because materialising
    the concatenated RGB+Depth descriptor for all 1500 training frames is what
    exhausts host memory at 1280-1536 channels.
    """
    def norm(t):
        x = (t if idx is None else t[idx]).float()
        x = x.reshape(-1, x.shape[-1])
        return x / (x.norm(dim=1, keepdim=True) + 1e-9)

    if mode == "rgb":
        out = norm(rgb_t)
    elif mode == "depth":
        out = norm(depth_t)
    else:
        out = torch.cat([norm(rgb_t), norm(depth_t)], dim=1)
        out = out / (out.norm(dim=1, keepdim=True) + 1e-9)
    return out.numpy()


def score_space(cache: Path, h5_path: Path, areas, shot, seeds, mode):
    """Per-seed F1 for one readout space."""
    from src.data.pineapple import PineappleH5

    b = torch.load(cache, weights_only=False)
    rtr, dtr, btr = b["rtr"], b["dtr"], b["btr"]
    rva, dva, bva, grid = b["rva"], b["dva"], b["bva"], b["grid"]

    tr = PineappleH5(h5_path, "train", size=544, augment=False, render_box_targets=False)
    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    with h5py.File(h5_path, "r") as h5:
        block = h5["block"][:]
    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])

    all_wh = np.concatenate([x[:, 2:] for x in bva if len(x)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    lab = [np.stack([patch_labels(x, grid, core=area_to_core(a)) for x in btr])
           for a in areas]

    fva = _descriptor(rva, dva, mode)          # 115 images: safe to build once
    # the readout's own width; in rgb+depth the descriptor is twice this, but
    # labelling rows with the concatenated width makes the 768-d trunk read as
    # "1536-d", which is exactly the confusion this table exists to remove
    dim = rtr.shape[-1]
    nva = len(rva)

    out = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        bl = rng.permutation(np.unique(tr_block))[:shot]
        pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
        sup = [btr[i] for i in pick]
        d = _descriptor(rtr, dtr, mode, idx=pick)
        proto = pyramid_prototype(d, [L[pick].ravel() for L in lab])
        if proto is None:
            continue
        thr = pick_threshold(list((d @ proto).reshape(len(pick), grid, grid)),
                             sup, min_dist)
        q = list((fva @ proto).reshape(nva, grid, grid))
        out.append(evaluate(q, bva, min_dist, thr)["f1"])
    del b, rtr, dtr, rva, dva, fva
    return np.array(out), int(dim)


def latex_table(rows, shot, seeds, mode) -> str:
    mlabel = {"rgb": "RGB", "depth": "Depth", "rgb+depth": r"RGB\,+\,Depth"}[mode]
    best = max(range(len(rows)), key=lambda i: rows[i][2].mean())
    lines = [r"\begin{table}[t]", r"  \centering", r"  \small",
             r"  \setlength{\tabcolsep}{6pt}",
             rf"  \caption{{Few-shot detection F1 ({mlabel}) in each of "
             r"AM-RADIO's readout spaces.}",
             r"  \label{tab:spaces}",
             r"  \begin{tabular}{lc}", r"    \toprule",
             r"    Readout space & \textbf{F1} \\", r"    \midrule"]
    for i, (label, dim, v) in enumerate(rows):
        cell = (rf"\textbf{{{v.mean():.3f}}} $\pm$ {v.std(ddof=1):.3f}" if i == best
                else rf"{v.mean():.3f} $\pm$ {v.std(ddof=1):.3f}")
        lines.append(rf"    {label} ({dim}-d) & {cell} \\")
        if i == 0:
            lines.append(r"    \midrule")
    note = (rf"{mlabel}, {shot} support images, mean $\pm$ standard deviation over "
            rf"{seeds} random support draws; the same draws are used for every row. "
            r"The image is encoded once by RADIO's shared 768-d trunk; each "
            r"remaining row applies one distillation head (a 10--12M-parameter MLP) "
            r"that projects those same tokens into one teacher's convention. The "
            r"Dimensions are the readout width; in RGB\,+\,Depth the two "
            r"modalities are L2-normalised separately and concatenated, so the "
            r"descriptor is twice that. The "
            r"heads are separate spaces, not a single fused one -- the fusion is "
            r"the trunk -- so no row has access to information the trunk lacks, and "
            r"differences reflect how the representation is shaped rather than what "
            r"it contains. Everything downstream is identical across rows. "
            r"\textbf{Bold} marks the best row.")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              rf"  \\[2pt] \parbox{{\linewidth}}{{\footnotesize {note}}}",
              r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--shot", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--mode", default="rgb+depth",
                    choices=("rgb", "depth", "rgb+depth"))
    ap.add_argument("--json", type=Path, default=Path("reports/adaptor_spaces.json"))
    ap.add_argument("--tex", type=Path, default=Path("paper/table_spaces.tex"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, store = [], {}
    for label, adaptor, cache in SPACES:
        cache = Path(cache)
        ensure_cache(adaptor, cache, args.h5, args.res, args.batch, dev)
        v, dim = score_space(cache, args.h5, args.areas, args.shot, args.seeds,
                             args.mode)
        rows.append((label, dim, v))
        store[adaptor or "backbone"] = {"label": label, "dim": dim,
                                        "mean": float(v.mean()),
                                        "sd": float(v.std(ddof=1)),
                                        "per_seed": [float(x) for x in v]}
        print(f"  {label:26s} {dim:5d}-d   F1 {v.mean():.3f} ± {v.std(ddof=1):.3f}",
              flush=True)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"shot": args.shot, "seeds": args.seeds, "areas": args.areas,
         "modality": args.mode, "spaces": store}, indent=2))
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text(
        f"% Auto-generated by scripts/adaptor_spaces_table.py -- {args.seeds} seeds.\n"
        "% Requires: \\usepackage{booktabs}\n\n"
        + latex_table(rows, args.shot, args.seeds, args.mode))

    base = store["backbone"]["per_seed"]
    print(f"\npaired vs the shared backbone ({args.seeds} seeds):")
    for label, adaptor, _ in SPACES[1:]:
        d = np.array(store[adaptor]["per_seed"]) - np.array(base)
        mu, h, _ = ci95(d)
        p = wilcoxon_p(d)
        ptxt = "n/a" if p is None else f"{p:.4f}"
        print(f"  {label:14s} {mu:+.4f} ±{h:.4f}  p={ptxt}  "
              f"ahead in {(d > 0).sum()}/{len(d)}")
    print(f"\nwrote {args.json}\nwrote {args.tex}")


if __name__ == "__main__":
    main()
