"""Zero/few-shot pineapple detection with a TEXT-derived prototype.

Same scoring machinery as `fewshot_detection.py` (prototype margin: cosine to
a positive prototype minus cosine to a background one, local maxima of the
score map are detections) but the positive and background prototypes come
from natural-language captions run through RADIO's SigLIP adaptor's text
tower, not from averaging labeled patches in support images. RADIO's SigLIP
adaptor is feature-distilled (confirmed against the checkpoint's teacher
config: `feature_distillation: True`), meaning its *dense* per-patch features
were explicitly trained to land in the same joint embedding space as SigLIP's
own text encoder -- unlike vanilla CLIP, whose patch tokens are not aligned to
text, only the pooled/global embedding is.

This makes a genuine 0-shot arm possible: build the prototype from captions
alone, touching zero images, and evaluate directly. It also makes an N-shot
variant possible where support images are used ONLY to pick the score
threshold (a single scalar) -- the prototype itself still never sees a
support image. That isolates one question: is a hand-written description of
"what a pineapple crown looks like" competitive with a prototype *learned*
from a handful of labeled examples?

Two important asymmetries against this method, spelled out rather than
buried in the numbers:

  1. It is RGB-only. There is no meaningful way to caption a depth map for a
     model whose text alignment was learned entirely from natural photos.
  2. Comparing it to the backbone-feature arms conflates "prototype source"
     with "feature space" -- SigLIP-adaptor features (1152-d, CLIP-aligned)
     are not the same representation as the raw backbone's (768-d,
     teacher-agnostic). There's no way around this: dot-producting a text
     embedding against backbone features would not be meaningful at all, so
     the SigLIP feature space is the only one this method can run in.

Usage
-----
    python scripts/fewshot_detection_text_proto.py --h5 data/pineapple_960x544.h5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pineapple import PineappleH5  # noqa: E402
from scripts.fewshot_detection import (  # noqa: E402
    RADIO_ROOT, RADIO_VERSION, _load_encoder, evaluate, extract, match, peaks,
    pick_threshold,
)

# Prompt-ensembled, like standard CLIP/SigLIP zero-shot practice: several
# phrasings per class, embeddings averaged then renormalised, rather than
# betting everything on one caption's exact wording. Negatives specifically
# describe leaf/canopy texture (not generic backgrounds) because that's the
# actual confusion class named in fewshot_detection.py's own docstring: "leaf
# texture is everywhere and is not far from crown texture."
POSITIVE_CAPTIONS = [
    "a pineapple fruit crown, yellow and green, seen from directly above",
    "an aerial photo of a ripe pineapple growing in a field",
    "a spiky pineapple top viewed from a drone overhead",
    "top-down view of a pineapple fruit surrounded by spiky leaves",
    "an overhead photo of a pineapple crown in a plantation",
]
NEGATIVE_CAPTIONS = [
    "green spiky leaves of a pineapple plant with no fruit visible",
    "an aerial photo of pineapple field foliage and leaves",
    "a dense canopy of long green leaves seen from above",
    "empty rows of pineapple plant leaves, no fruit",
    "bare soil and leaves in a farm field, aerial view",
]


@torch.no_grad()
def text_prototype(model, adaptor_name: str, device: str) -> np.ndarray:
    """Mean-pooled, prompt-ensembled positive minus negative caption embedding."""
    adaptor = model.adaptors[adaptor_name]

    def embed(captions):
        tok = adaptor.tokenizer(captions).to(device)
        emb = F.normalize(adaptor.encode_text(tok, normalize=False).float(), dim=-1)
        return F.normalize(emb.mean(0), dim=-1)

    pos = embed(POSITIVE_CAPTIONS)
    neg = embed(NEGATIVE_CAPTIONS)
    return (pos - neg).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5", type=Path, default=Path("data/pineapple_960x544.h5"))
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shots", type=int, nargs="+", default=[0, 1, 2, 4, 10, 20])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--radio-root", type=Path, default=RADIO_ROOT)
    ap.add_argument("--radio-version", default=RADIO_VERSION)
    ap.add_argument("--radio-adaptor", default="siglip", choices=("siglip", "clip"))
    ap.add_argument("--cache", type=Path,
                     default=Path("/data/mgonzalez/scratch/fewshot_cache/fewshot_512_radio_siglip.pt"),
                     help="defaults onto /data, not the repo's data/cache/ (/work has a tight quota)")
    ap.add_argument("--out", type=Path, default=Path("reports/fewshot_detection_radio_text.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = PineappleH5(args.h5, "train", size=544, augment=False, render_box_targets=False)
    va = PineappleH5(args.h5, "val", size=544, augment=False, render_box_targets=False)
    with h5py.File(args.h5, "r") as h5:
        block = h5["block"][:]

    tr_rows = [i for i in range(len(tr)) if tr._has_labels[tr.indices[i]]]
    va_rows = [i for i in range(len(va)) if va._has_labels[va.indices[i]]]
    print(f"annotated: {len(tr_rows)} train, {len(va_rows)} val")

    if args.cache.exists():
        print(f"loading cached features from {args.cache}")
        b = torch.load(args.cache, weights_only=False)
        rtr, btr, rva, bva, grid = b["rtr"], b["btr"], b["rva"], b["bva"], b["grid"]
    else:
        # extract() also pulls depth features; unused here (see module
        # docstring on why depth has no meaningful caption) but reusing the
        # existing extraction path outright is far simpler than forking it.
        print(f"extracting RADIO+{args.radio_adaptor} features (train: rgb)")
        rtr, _, btr, grid = extract(tr, tr_rows, args.res, args.batch, device,
                                    encoder="radio", radio_root=args.radio_root,
                                    radio_version=args.radio_version,
                                    radio_adaptor=args.radio_adaptor)
        print(f"\nextracting RADIO+{args.radio_adaptor} features (val: rgb)")
        rva, _, bva, _ = extract(va, va_rows, args.res, args.batch, device,
                                 encoder="radio", radio_root=args.radio_root,
                                 radio_version=args.radio_version,
                                 radio_adaptor=args.radio_adaptor)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"rtr": rtr, "btr": btr, "rva": rva, "bva": bva, "grid": grid}, args.cache)
        print(f"\ncached to {args.cache}")

    all_wh = np.concatenate([b[:, 2:] for b in bva if len(b)])
    min_dist = max(1, int(round(np.median(all_wh) * grid)))
    print(f"grid {grid}x{grid}; median object {np.median(all_wh) * grid:.1f} patches "
          f"-> peak separation {min_dist}")

    print(f"building text prototype from {len(POSITIVE_CAPTIONS)} positive / "
          f"{len(NEGATIVE_CAPTIONS)} negative captions ({args.radio_adaptor} text tower)")
    model, _, _ = _load_encoder("radio", device, None, args.radio_root,
                                args.radio_version, radio_adaptor=args.radio_adaptor)
    proto = text_prototype(model, args.radio_adaptor, device)
    del model
    torch.cuda.empty_cache()

    tr_block = np.array([block[tr.indices[i]] for i in tr_rows])
    desc_tr = F.normalize(rtr.float(), dim=-1)
    desc_va = F.normalize(rva.float(), dim=-1).flatten(0, 2).numpy()
    va_shape = (len(rva), grid, grid)
    q_all = (desc_va @ proto).reshape(va_shape)   # score map is identical for every shot count

    results = {}
    print(f"\n{'shots':>6}  {'F1':>7}{'R':>7}{'P':>7}{'cMAE':>8}   threshold")
    for n_shot in args.shots:
        if n_shot == 0:
            # No labels at all -- fixed zero-crossing threshold, not fitted.
            # proto is a *difference* of normalised caption embeddings, so a
            # patch scoring > 0 is (by the captions) more pineapple-like than
            # leaf-like; this is a natural default, not a calibrated cut.
            thr = 0.0
            r = evaluate(list(q_all), bva, min_dist, thr)
            r["threshold"] = thr
            r["threshold_source"] = "fixed (uncalibrated, 0-shot)"
            results[str(n_shot)] = r
            print(f"{n_shot:6d}  {r['f1']:7.3f}{r['recall']:7.3f}{r['precision']:7.3f}"
                  f"{r['count_mae']:8.2f}   0.000 (uncalibrated)")
            continue

        per = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            blocks = rng.permutation(np.unique(tr_block))[:n_shot]
            pick = np.array([rng.choice(np.nonzero(tr_block == b)[0]) for b in blocks])
            sup_boxes = [btr[i] for i in pick]

            sup_flat = desc_tr[pick].flatten(0, 2).numpy()
            sup_scores = list((sup_flat @ proto).reshape(len(pick), grid, grid))
            thr = pick_threshold(sup_scores, sup_boxes, min_dist)
            r = evaluate(list(q_all), bva, min_dist, thr)
            r["threshold"] = thr
            per.append(r)

        agg = {k: float(np.mean([x[k] for x in per])) for k in ("f1", "recall", "precision", "count_mae")}
        agg["f1_std"] = float(np.std([x["f1"] for x in per]))
        agg["threshold_source"] = f"support images only (F1-maximised over {args.seeds} draws)"
        results[str(n_shot)] = agg
        print(f"{n_shot:6d}  {agg['f1']:7.3f}{agg['recall']:7.3f}{agg['precision']:7.3f}"
              f"{agg['count_mae']:8.2f}   {np.mean([x['threshold'] for x in per]):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "grid": int(grid), "min_dist": int(min_dist), "seeds": args.seeds,
        "n_val_images": len(va_rows), "n_val_boxes": int(sum(len(b) for b in bva)),
        "n_train_annotated": len(tr_rows),
        "adaptor": args.radio_adaptor,
        "positive_captions": POSITIVE_CAPTIONS,
        "negative_captions": NEGATIVE_CAPTIONS,
        "matching": "prediction counts when its centre lands inside a ground-truth box",
        "prototype_source": "text captions only, never touches an image",
        "threshold_source": "0-shot: fixed at 0.0; N-shot: F1-maximised on N support images",
        # keep the same results[mode][shot] shape fewshot_detection.py's JSON uses,
        # with "rgb" as the sole mode -- there is no depth or rgb+depth arm here
        "results": {"rgb": results},
    }, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
