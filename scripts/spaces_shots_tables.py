"""Label-efficiency across every AM-RADIO readout space: shots x spaces x modality.

Produces three LaTeX tables -- RGB, Depth, RGB+Depth -- each with support size
down the rows and readout space across the columns, so one page shows how every
distilled embedding behaves as labels accumulate.

    backbone   768-d   the shared, teacher-agnostic trunk
    clip      1280-d   imitates CLIP
    siglip    1152-d   imitates SigLIP
    dino_v2   1536-d   imitates DINOv2
    sam       1280-d   imitates SAM

The image is encoded once by the trunk; each head is a 10-12M-parameter MLP
projecting those same tokens into one teacher's convention. No head can see
anything the trunk did not encode, so differences are about how the
representation is *shaped*.

Disk discipline
---------------
The five caches total ~37 GB at RGB+Depth. This script extracts one space,
scores every (modality, shot) cell for it, records the result, then **deletes
that cache before starting the next space** -- peak usage stays around 10 GB and
nothing is left behind. Results are checkpointed to the JSON after each space,
so an interrupted run resumes rather than restarting (`--resume`, the default).

Because extraction dominates the runtime (~35-45 min for all five), the table
rendering is separable: `--tables-only` re-reads the JSON and re-emits the LaTeX
without touching a GPU.

    python scripts/spaces_shots_tables.py                # full run
    python scripts/spaces_shots_tables.py --tables-only  # re-render from JSON
    python scripts/spaces_shots_tables.py --keep-cache   # do not delete caches
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fewshot_detection import (area_to_core, evaluate, extract,  # noqa: E402
                                       patch_labels, pick_threshold,
                                       pyramid_prototype)

RADIO_ROOT = Path("/home/tico/Desktop/research/RADIO-Det/RADIO")
RADIO_VERSION = "radio_v2.5-b"
# key, column label, adaptor name (None = raw trunk), cache path
SPACES = [
    ("backbone", "Backbone", None, "data/cache/fewshot_512_radio.pt"),
    ("clip", "CLIP head", "clip", "data/cache/fewshot_512_radio_clip.pt"),
    ("siglip", "SigLIP head", "siglip", "data/cache/fewshot_512_radio_siglip.pt"),
    ("dino_v2", "DINOv2 head", "dino_v2", "data/cache/fewshot_512_radio_dinov2.pt"),
    ("sam", "SAM head", "sam", "data/cache/fewshot_512_radio_sam.pt"),
]
MODE_LABEL = {"rgb": "RGB", "depth": "Depth", "rgb+depth": r"RGB\,+\,Depth"}


def ensure_cache(adaptor, cache: Path, h5_path, res, batch, device) -> bool:
    """-> True if this call created the cache (so the caller may delete it)."""
    if cache.exists():
        head = torch.load(cache, weights_only=False, mmap=True)
        if "dtr" in head and "dva" in head:
            return False
        del head
    from src.data.pineapple import PineappleH5

    print(f"    extracting {adaptor or 'backbone'} ...", flush=True)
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
    return True


def _descriptor(rgb_t, depth_t, mode, idx=None):
    """(N,G,G,C) fp16 -> (N*G*G, C or 2C) float32, L2-normalised.

    Built only for the images requested, because materialising the concatenated
    RGB+Depth descriptor for all 1500 training frames exhausts host memory at
    1280-1536 channels.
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


def score_space(cache: Path, h5_path, areas, modes, shots, seeds):
    """-> ({mode: {shot: [per-seed F1]}}, readout_dim)."""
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
    nva, dim = len(rva), int(rtr.shape[-1])

    out = {m: {str(s): [] for s in shots} for m in modes}
    for mode in modes:
        fva = _descriptor(rva, dva, mode)      # 115 images: safe to build once
        t0 = time.time()
        for shot in shots:
            for seed in range(seeds):
                # identical draw to every other experiment -> rows stay paired
                rng = np.random.default_rng(seed)
                bl = rng.permutation(np.unique(tr_block))[:shot]
                pick = np.array([rng.choice(np.nonzero(tr_block == x)[0]) for x in bl])
                sup = [btr[i] for i in pick]
                d = _descriptor(rtr, dtr, mode, idx=pick)
                proto = pyramid_prototype(d, [L[pick].ravel() for L in lab])
                if proto is None:
                    continue
                thr = pick_threshold(
                    list((d @ proto).reshape(len(pick), grid, grid)), sup, min_dist)
                q = list((fva @ proto).reshape(nva, grid, grid))
                out[mode][str(shot)].append(evaluate(q, bva, min_dist, thr)["f1"])
        print(f"      {mode:10s} done [{time.time() - t0:.0f}s]", flush=True)
        del fva
    del b, rtr, dtr, rva, dva
    return out, dim


def latex_table(doc, mode, single_column=True) -> str:
    """Render one modality.

    `single_column=True` targets a ~245pt measure in a two-column paper, which
    is less than half the width a full-width float gets. Three things buy that
    back without dropping the standard deviation: the sd becomes a math
    subscript (typeset ~70% size), the readout dimensions move from a header
    sub-line into the caption, and the body is scriptsize with tight column
    separation. Set False for the wide `table*` version.
    """
    shots, seeds = doc["shots"], doc["seeds"]
    keys = [k for k, *_ in SPACES if k in doc["results"]]
    labels = {k: lab for k, lab, *_ in SPACES}
    short = {"backbone": "Backbone", "clip": "CLIP", "siglip": "SigLIP",
             "dino_v2": "DINOv2", "sam": "SAM"}
    dims = doc["dims"]

    def cell(k, s, bold):
        v = np.array(doc["results"][k][mode][str(s)])
        if not len(v):
            return "--"
        m, sd = v.mean(), v.std(ddof=1)
        if single_column:
            # subscripted sd: same information, roughly half the width
            body = rf"\mathbf{{{m:.3f}}}" if bold else f"{m:.3f}"
            return rf"${body}_{{\pm{sd:.3f}}}$"
        txt = rf"{m:.3f} $\pm$ {sd:.3f}"
        return rf"\textbf{{{m:.3f}}} $\pm$ {sd:.3f}" if bold else txt

    if single_column:
        head = [r"\textbf{N}"] + [rf"\textbf{{{short[k]}}}" for k in keys]
    else:
        head = [r"\textbf{Support}"] + [
            rf"\shortstack{{{labels[k]}\\{{\footnotesize {dims[k]}-d}}}}" for k in keys]

    rows = []
    for s in shots:
        means = {k: float(np.mean(doc["results"][k][mode][str(s)]))
                 for k in keys if doc["results"][k][mode][str(s)]}
        best = max(means, key=means.get) if means else None
        rows.append([rf"\textbf{{{s}}}"] + [cell(k, s, k == best) for k in keys])

    dim_txt = ", ".join(f"{short[k]} {dims[k]}-d" for k in keys)
    note = (rf"F1 on {MODE_LABEL[mode]}, mean$_{{\pm\text{{sd}}}}$ over {seeds} random "
            rf"support draws; $N$ is the number of annotated support images. Every "
            r"cell at a given $N$ uses the same draws, so columns are paired. The "
            r"image is encoded once by RADIO's shared 768-d trunk; each remaining "
            r"column applies one distillation head (a 10--12M-parameter MLP) "
            r"projecting those same tokens into one teacher's convention, so no "
            r"column sees information the trunk lacks. Readout widths: "
            rf"{dim_txt}. \textbf{{Bold}} marks the best space at each $N$.")

    env = "table" if single_column else "table*"
    size = r"  \scriptsize" if single_column else r"  \small"
    sep = "2pt" if single_column else "4pt"
    lines = [rf"\begin{{{env}}}[t]", r"  \centering", size,
             rf"  \setlength{{\tabcolsep}}{{{sep}}}",
             rf"  \caption{{Label efficiency of each AM-RADIO readout space "
             rf"({MODE_LABEL[mode]}).}}",
             rf"  \label{{tab:spaces-{mode.replace('+', '')}}}",
             r"  \begin{tabular}{l" + "c" * len(keys) + "}", r"    \toprule",
             "    " + " & ".join(head) + r" \\", r"    \midrule"]
    lines += ["    " + " & ".join(r) + r" \\" for r in rows]
    lines += [r"    \bottomrule", r"  \end{tabular}",
              rf"  \\[2pt] \parbox{{\linewidth}}{{\scriptsize {note}}}",
              rf"\end{{{env}}}", ""]
    return "\n".join(lines)


def write_tables(doc, outdir: Path, single_column=True):
    for mode in doc["modes"]:
        p = outdir / f"table_spaces_{mode.replace('+', '')}.tex"
        p.write_text(
            f"% Auto-generated by scripts/spaces_shots_tables.py -- "
            f"{doc['seeds']} seeds.\n"
            "% Requires: \\usepackage{booktabs}, \\usepackage{amsmath}\n\n"
            + latex_table(doc, mode, single_column))
        print(f"  wrote {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--areas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--modes", nargs="+", default=["rgb", "depth", "rgb+depth"])
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 10, 20, 40])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--json", type=Path, default=Path("reports/spaces_shots.json"))
    ap.add_argument("--outdir", type=Path, default=Path("paper"))
    ap.add_argument("--keep-cache", action="store_true",
                    help="do not delete each feature cache after scoring it")
    ap.add_argument("--wide", action="store_true",
                    help="emit full-width table* instead of single-column table")
    ap.add_argument("--tables-only", action="store_true",
                    help="re-render LaTeX from the existing JSON, no GPU")
    args = ap.parse_args()

    if args.tables_only:
        write_tables(json.loads(args.json.read_text()), args.outdir,
                     single_column=not args.wide)
        return

    doc = {"seeds": args.seeds, "shots": args.shots, "modes": args.modes,
           "areas": args.areas, "res": args.res, "results": {}, "dims": {}}
    if args.json.exists():                      # resume an interrupted run
        prev = json.loads(args.json.read_text())
        if (prev.get("shots") == args.shots and prev.get("modes") == args.modes
                and prev.get("seeds") == args.seeds):
            doc = prev
            print(f"resuming; already done: {sorted(doc['results'])}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_all = time.time()
    for key, label, adaptor, cache in SPACES:
        if key in doc["results"]:
            print(f"[{label}] already in {args.json}, skipping", flush=True)
            continue
        print(f"[{label}]", flush=True)
        cache = Path(cache)
        created = ensure_cache(adaptor, cache, args.h5, args.res, args.batch, dev)
        res, dim = score_space(cache, args.h5, args.areas, args.modes,
                               args.shots, args.seeds)
        doc["results"][key] = res
        doc["dims"][key] = dim
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(doc, indent=2))   # checkpoint per space
        if created and not args.keep_cache:
            cache.unlink()
            print(f"    removed {cache} (peak disk stays ~10 GB)", flush=True)
        print(f"    [{(time.time() - t_all) / 60:.1f} min elapsed]", flush=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_tables(doc, args.outdir, single_column=not args.wide)

    for mode in args.modes:
        print(f"\n=== {mode} — F1 mean over {args.seeds} seeds ===")
        keys = [k for k, *_ in SPACES if k in doc["results"]]
        print(f"{'shots':>6} " + "".join(f"{k:>14}" for k in keys))
        for s in args.shots:
            row = ""
            for k in keys:
                v = doc["results"][k][mode][str(s)]
                row += f"{np.mean(v):14.3f}" if v else f"{'--':>14}"
            print(f"{s:6d} {row}")
    print(f"\ntotal {(time.time() - t_all) / 60:.1f} min")
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
