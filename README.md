# DepthLoRA-RAE

Joint RGB + depth + bounding-box generation in a Representation-Autoencoder
latent, on a pineapple aerial dataset. See [DESIGN.md](DESIGN.md) for the
architecture rationale and the experiment plan.

## Data pipeline

```bash
# 1. pack both zips + the label CSV into one HDF5 (~3 min, 10.3 GB out)
python scripts/build_h5.py --out data/pineapple_960x544.h5

# 2. assign a scene-level, leak-audited train/val/test split
python scripts/make_splits.py --h5 data/pineapple_960x544.h5

# 3. sanity check: montages + box render/decode round trip
python scripts/inspect_h5.py --h5 data/pineapple_960x544.h5 --out reports/

# 4. (optional) re-derive the centre-blob width for a given latent resolution
python scripts/sweep_heatmap.py --h5 data/pineapple_960x544.h5
```

Steps 1 and 2 are the only ones that touch the source zips on the backup drive;
everything downstream reads the HDF5.

## Dataset

4908 paired frames, 1920×1088, stored at 960×544 (exact 2× box average, aspect
preserved, lossless with respect to a 256- or 512-px training pipeline).
1995 frames carry box annotations (17609 boxes, one class).

| split | frames | annotated | boxes | blocks | sessions |
|---|---|---|---|---|---|
| train | 3536 | 1500 | 14097 | 67 | 9 |
| val | 381 | 115 | 769 | 10 | 5 |
| test | 346 | 155 | 1083 | 9 | 5 |
| *dropped* | *645* | *225* | *1660* | — | — |

These are drone video frames, so the split is by **capture order**: contiguous
60-frame blocks assigned whole, with a 20-frame buffer discarded at every
cross-split boundary (where frame-to-frame overlap reaches the noise floor), plus
removal of cross-session revisits. Nearest train↔test frames are 21 capture
positions apart, against **1** for a frame-level random split. 13.1% of frames
are discarded to buy that. Details in [DESIGN.md §2](DESIGN.md).

## Usage

```python
from src.data.pineapple import PineappleH5, collate

ds = PineappleH5("data/pineapple_960x544.h5", "train")   # size=512 by default
# -> rgb (3,S,S) and depth (1,S,S) in [-1,1], heat (1,S,S), size_map (2,S,S),
#    size_mask (1,S,S), boxes (K,4) cxcywh, has_labels ()
```

512 is the RAE input: 512 → 448 internally → DINOv2 patch-14 → **32×32 = 1024
tokens**. A 16×16 latent (from 256px input) cannot carry the centre heatmap —
see [DESIGN.md §5](DESIGN.md). The cost is that crops can only vary over
[512, 544] px, so there is almost no scale augmentation left; translation and
the dihedral group are unaffected.

`has_labels` gates the box losses — frames without it were never annotated, and
are not verified-empty images.
