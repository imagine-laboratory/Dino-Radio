# DepthLoRA-RAE

Joint RGB + depth + bounding-box generation in a Representation-Autoencoder
latent, on a pineapple aerial dataset. See [DESIGN.md](DESIGN.md) for the
architecture rationale and the experiment plan.

## Environment

```bash
conda env create -f environment.yml   # first time
conda env update -f environment.yml -n depthlora --prune   # after environment.yml changes
conda activate depthlora
```

One environment runs both stage-1 training arms — the vit arm imports RAE's
`GeneralDecoder` as plain source via `--rae-root`, so it doesn't need RAE's own
environment. CUDA wheels are pinned to cu128; see the comment at the top of
[environment.yml](environment.yml) if your driver reports a different max
CUDA version.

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

## Stage-1 training

Frozen DINOv2 encoder, a decoder trained to reconstruct RGB + depth. Two
decoder arms share one script, run from a YAML config rather than long flag
lists:

```bash
python scripts/train_stage1.py --config configs/stage1_conv.yaml   # conv decoder, from scratch
python scripts/train_stage1.py --config configs/stage1_vit.yaml    # RAE's pretrained ViT-XL, fine-tuned
```

Running both matters: swapping architecture *and* fine-tuning at once would
confound "convolutional beats ViT" with "trained on pineapples beats
ImageNet" — the vit arm is the control that separates them. The vit config
additionally needs a checked-out RAE repo on disk at `rae_root:`.

A config file sets argument *defaults* — any flag also passed on the command
line still overrides it, so a quick smoke test doesn't need its own config:

```bash
python scripts/train_stage1.py --config configs/stage1_conv.yaml --steps 100 --val-interval 50
```

`configs/*.yaml` keys map onto `scripts/train_stage1.py`'s flags (nested
blocks flatten with `_`, e.g. `wandb: {project: ...}` → `--wandb-project`);
run `python scripts/train_stage1.py --help` for the full flag list and
defaults.

Runs log to Weights & Biases by default (project `FUNDATIONAL-RAE`, entity
`imagine-laboratory-conare`), reading `WANDB_API_KEY` from the environment —
set it before training, and pass `--no-wandb` / set `wandb.enabled: false` to
turn it off. Training is step-based, not epoch-based, so logging follows one
clock throughout: every `log_interval` step logs the scalar training metrics
*and* an RGB + depth reconstruction grid (real samples on top, reconstructions
below, a couple of random val examples). A full val-set pass (PSNR/L1 over
the val loader) is heavier and stays on the coarser `val_interval`.
Checkpoints, `args.json`, and `history.json` are written locally to
`runs/stage1_<decoder>/` regardless of W&B.

Every `fid_kid_interval` steps (default 5) also logs FID/KID — the same
torchmetrics setup as [scripts/eval_recon.py](scripts/eval_recon.py) — rescored
from scratch against just the current train batch, as a cheap trend line
during training. It's not a substitute for `eval_recon.py`'s proper test-set
numbers: at batch-sized N, FID's bias term dominates and KID is noisy, so
treat it as a trend, not an absolute score.
