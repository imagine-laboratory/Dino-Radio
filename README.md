# DepthLoRA-RAE

Joint RGB + depth + bounding-box generation in a Representation-Autoencoder
latent, on a pineapple aerial dataset. See [DESIGN.md](DESIGN.md) for the
architecture rationale and the experiment plan.

This README is written so a new machine can go from `git clone` to every
number and figure in `reports/`. Everything heavy (datasets, checkpoints,
`runs/`, `reports/`, `exports/`) is git-ignored on purpose — clone gets you
code only, this file tells you what else to fetch or rebuild and how.

## 1. Clone and get the code onto a machine

```bash
git clone git@github.com:ManfredGonzalez/OD-Fund-D.git
cd OD-Fund-D
```

Two sibling repos need to sit next to this one (`../RAE`, `../RADIO`) — see
§3. The default `--rae-root`/`--radio-root` flags throughout the scripts
assume that exact layout:

```
some-parent-dir/
├── OD-Fund-D/   (this repo)
├── RAE/         (§3.2 -- only needed for the ViT-decoder arms)
└── RADIO/       (§3.3 -- only needed for the RADIO-encoder arms)
```

If your layout differs, every script that needs one takes `--rae-root` /
`--radio-root` explicitly; nothing is hardcoded beyond the default.

## 2. Environment

```bash
conda env create -f environment.yml   # first time
conda env update -f environment.yml -n depthlora --prune   # after environment.yml changes
conda activate depthlora
```

`requirements.txt` is the pip-only equivalent (`python -m venv .venv &&
.venv/bin/pip install -r requirements.txt`) for anyone not on conda — keep
the two in sync if you add a dependency, they drift silently otherwise (they
already have once; see the `open_clip_torch`/`reportlab`/`wandb`/`pyyaml`
entries in both, added when that happened here).

One environment runs every arm in this repo — DINOv2 and AM-RADIO encoders,
both decoders, both few-shot detection methods, both PDF reports. CUDA wheels
are pinned to cu128; see the comment at the top of
[environment.yml](environment.yml) if your driver reports a different max
CUDA version. `nvidia-smi` reports the ceiling; the wheel's runtime must be
≤ that.

## 3. Heavy files this repo does not vendor

Nothing in this section is downloaded automatically by `git clone` — that is
the point of the `.gitignore` rules for `/data/`, `/exports/`, `/reports/`,
`/runs/`, `*.pt`, `*.h5`, etc. Get each of these once, then everything in
§5–§8 runs from what's on disk.

| # | What | Size | Where it comes from | Where it goes |
|---|---|---|---|---|
| 3.1 | Pineapple dataset (2 zips + label CSV) | 13.2 + 2.2 GB | private — see below | anywhere; point `scripts/build_h5.py` at it |
| 3.2 | RAE repo + ViT-XL decoder checkpoint | ~1.6 GB checkpoint | see below | `../RAE/` |
| 3.3 | RADIO repo | code only | `github.com/NVlabs/RADIO` | `../RADIO/` |
| 3.4 | AM-RADIO checkpoint (`radio_v2.5-b`) | 649 MB | `huggingface.co/nvidia/RADIO`, public | anywhere; point `--radio-version` at it |
| 3.5 | DINOv2-B-with-registers | ~350 MB | `huggingface.co/facebook/dinov2-with-registers-base`, public | auto, HF cache |
| 3.6 | SigLIP (`ViT-SO400M-14-SigLIP-384`) | ~1.7 GB | via `open_clip`, public | auto, HF cache |

### 3.1 Pineapple dataset

Not publicly hosted — this is the lab's own drone captures. `scripts/build_h5.py`
hardcodes its two source files at the top of the file:

```python
RGB_ZIP   = "/media/tico/BACKUP-DIDI/pineapple/FULL_VERTICAL_PINEAPPLE.zip"     # 4908 x 1920x1088 RGB PNG, 13.2 GB
DEPTH_ZIP = "/media/tico/BACKUP-DIDI/pineapple/FULL_UNIFIED_DEPTH_BASE_V2.zip"  # 4908 x 1920x1088 L PNG,   2.2 GB
```

Get the two zips and the label CSV from whoever holds the project's data (ask
the repo owner), edit those two constants to wherever you put them, then run
§4. If you already have the packed `data/pineapple_960x544.h5` (9.6 GB)
directly, skip `build_h5.py` entirely and start at `make_splits.py`.

### 3.2 RAE (needed only for `--decoder vit` arms)

This checkout's `../RAE` has no recorded git remote or README — it appears
to have been set up by hand, not `git clone`d, and this repo does not know
the upstream URL for either the RAE source (`stage1/decoders/decoder.py`,
providing `GeneralDecoder`) or the pretrained checkpoint
(`models/decoders/dinov2/wReg_base/ViTXL_n08_i512/model.pt`, ~1.6 GB, a
DINOv2→RGB decoder RAE released pretrained). Ask whoever set up this project
for a copy of `../RAE`, or check RAE's own paper (`papers_of_interest/RAE_paper.pdf`)
for its current official release. Once you have it, `../RAE/` needs at least:

```
RAE/
├── configs/decoder/ViTXL/config.json
├── src/stage1/decoders/decoder.py         (GeneralDecoder)
└── models/decoders/dinov2/wReg_base/ViTXL_n08_i512/model.pt
```

If you only care about the `conv`/`conv_bottleneck` decoder arms (trained
from scratch, no pretrained prior), you can skip RAE entirely — those never
import it.

### 3.3 RADIO (needed only for RADIO-encoder arms)

A real, public clone:

```bash
git clone git@github.com:NVlabs/RADIO.git ../RADIO
# or: git clone https://github.com/NVlabs/RADIO.git ../RADIO
```

### 3.4 AM-RADIO checkpoint

`radio_v2.5-b` (ViT-B/16, 768-d — chosen to match `dinov2-with-registers-base`'s
size class so the pretrained RAE ViT-XL decoder's `decoder_embed` still loads
by shape). Compute nodes without outbound internet need this pre-fetched to a
local path and passed via `--radio-version`/`radio_version:`; every config
and script in this repo defaults to a local path, not a live URL, for exactly
that reason:

```bash
mkdir -p /data/mgonzalez/.cache/radio
curl -L "https://huggingface.co/nvidia/RADIO/resolve/main/radio-v2.5-b_half.pth.tar?download=true" \
    -o /data/mgonzalez/.cache/radio/radio-v2.5-b_half.pth.tar
```

(That exact path is `scripts/fewshot_detection.py`'s `RADIO_VERSION` default
and every `configs/*_radio.yaml`'s `radio_version:` — change both together if
you put it elsewhere, or just overwrite the same path so nothing else needs editing.)

### 3.5 / 3.6 DINOv2 and SigLIP

Both are pulled automatically the first time a script needs them —
`transformers.AutoModel.from_pretrained("facebook/dinov2-with-registers-base")`
for DINOv2, `open_clip` (which itself needs a Hugging Face tokenizer config
download) for SigLIP — into whatever `HF_HOME` is set to. On a cluster where
compute nodes lack internet, run the first invocation once with network
access (e.g. from the login node's environment, or with `HF_HUB_OFFLINE`
unset) so the cache is warm before submitting jobs with `HF_HUB_OFFLINE=1`.

## 4. Data pipeline

```bash
# 1. pack both zips + the label CSV into one HDF5 (~3 min, 9.6 GB out)
python scripts/build_h5.py --out data/pineapple_960x544.h5

# 2. assign a scene-level, leak-audited train/val/test split
python scripts/make_splits.py --h5 data/pineapple_960x544.h5

# 3. sanity check: montages + box render/decode round trip
python scripts/inspect_h5.py --h5 data/pineapple_960x544.h5 --out reports/

# 4. (optional) re-derive the centre-blob width for a given latent resolution
python scripts/sweep_heatmap.py --h5 data/pineapple_960x544.h5
```

Steps 1 and 2 are the only ones that touch the source zips (§3.1); everything
downstream reads the HDF5.

## 5. Dataset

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

## 6. Usage

```python
from src.data.pineapple import PineappleH5, collate

ds = PineappleH5("data/pineapple_960x544.h5", "train")   # size=512 by default
# -> rgb (3,S,S) and depth (1,S,S) in [-1,1], heat (1,S,S), size_map (2,S,S),
#    size_mask (1,S,S), boxes (K,4) cxcywh, has_labels ()
```

512 is the RAE/DINOv2 input: 512 → 448 internally → DINOv2 patch-14 → **32×32
= 1024 tokens**. The AM-RADIO arms use 512 directly (patch-16 → also 32×32 —
see §7.2). A 16×16 latent (from 256px input) cannot carry the centre heatmap —
see [DESIGN.md §5](DESIGN.md). The cost is that crops can only vary over
[512, 544] px, so there is almost no scale augmentation left; translation and
the dihedral group are unaffected.

`has_labels` gates the box losses — frames without it were never annotated, and
are not verified-empty images.

## 7. Stage-1 training: frozen encoder → decoder → RGB + depth

Frozen encoder (DINOv2 or AM-RADIO), a decoder trained to reconstruct RGB +
depth. Every arm shares one script, run from a YAML config rather than a long
flag list:

```bash
python scripts/train_stage1.py --config configs/stage1_conv.yaml
```

A config file sets argument *defaults* — any flag also passed on the command
line still overrides it, so a quick smoke test doesn't need its own config:

```bash
python scripts/train_stage1.py --config configs/stage1_conv.yaml --steps 100 --val-interval 50
```

`configs/*.yaml` keys map onto `scripts/train_stage1.py`'s flags (nested
blocks flatten with `_`, e.g. `wandb: {project: ...}` → `--wandb-project`);
run `python scripts/train_stage1.py --help` for the full flag list and
defaults.

### 7.1 The twelve arms

| Config | Decoder | Encoder | Critic |
|---|---|---|---|
| `stage1_conv.yaml` | conv, from scratch | DINOv2 | RGB |
| `stage1_conv_bottleneck.yaml` | conv, deep bottleneck | DINOv2 | RGB |
| `stage1_vit.yaml` | RAE ViT-XL, fine-tuned | DINOv2 | RGB (superseded by `vit_fix`) |
| `stage1_vit_fix.yaml` | RAE ViT-XL, fine-tuned | DINOv2 | RGB |
| `stage1_vit_freeze.yaml` | RAE ViT-XL, last N blocks only | DINOv2 | RGB |
| `stage1_vit_jointdisc.yaml` | RAE ViT-XL, fine-tuned | DINOv2 | joint RGB+depth |
| `stage1_conv_radio.yaml` | conv, from scratch | AM-RADIO | RGB |
| `stage1_conv_bottleneck_radio.yaml` | conv, deep bottleneck | AM-RADIO | RGB |
| `stage1_conv_jointdisc_radio.yaml` | conv, from scratch | AM-RADIO | joint RGB+depth |
| `stage1_conv_bottleneck_jointdisc_radio.yaml` | conv, deep bottleneck | AM-RADIO | joint RGB+depth |
| `stage1_vit_fix_radio.yaml` | RAE ViT-XL, fine-tuned | AM-RADIO | RGB |
| `stage1_vit_jointdisc_radio.yaml` | RAE ViT-XL, fine-tuned | AM-RADIO | joint RGB+depth |

Running the DINOv2/RADIO pair of an arm with everything else held constant is
the point — it isolates the encoder as the one variable. Same logic for
`conv` vs `vit`: swapping architecture *and* fine-tuning at once would
confound "convolutional beats ViT" with "trained on pineapples beats
ImageNet"; the `vit` arm's fully-fine-tuned run is the control.

### 7.2 DINOv2 vs AM-RADIO, concretely

`--encoder {dinov2,radio}` (also `--encoder-id`, `--radio-root`,
`--radio-version`, in both `train_stage1.py` and every `fewshot_detection*.py`
script) is the switch. AM-RADIO's patch size is 16, not DINOv2's 14, so the
`_radio.yaml` configs use `encoder_input: 512` where the DINOv2 configs use
448 — both land on the same 32×32 token grid, which is what keeps the
`vit`-decoder arms' pretrained `decoder_embed` shape-compatible across the
swap. See `src/models/rgbd_rae.py`'s module docstring for the full mechanism.

### 7.3 Logging, checkpoints, disk

Runs log to Weights & Biases by default (project `FUNDATIONAL-RAE`, entity
`imagine-laboratory-conare`), reading `WANDB_API_KEY` from the environment —
set it before training, and pass `--no-wandb` / set `wandb.enabled: false` to
turn it off. Training is step-based, not epoch-based: every `log_interval`
step logs scalars *and* an RGB + depth reconstruction grid; a full val-set
pass stays on the coarser `val_interval`. Checkpoints, `args.json`, and
`history.json` land locally at `runs/stage1_<name>/` regardless of W&B —
`final.pt` only appears on a completed run; `last.pt` alone (no `final.pt`)
means it didn't finish.

**Disk note, learned the hard way on this project's cluster:** stage-1
checkpoints and `wandb/` image logs live under `/work` (or your project
dir's home mount), which may carry a hard per-user quota far smaller than
the dataset. Large *derived* artefacts this repo's own scripts produce —
cached few-shot features especially, §8 — should go on a bigger, non-quota
(or separately-quota'd) filesystem instead. Every script here that writes
one of those defaults its `--cache` path there for exactly that reason; see
the comment at the top of `scripts/make_radio_vs_dino_report.py`.

## 8. Few-shot detection

A separate, from-scratch (nothing trained) probe of the frozen encoders:
`scripts/fewshot_detection.py` builds a positive/background prototype from a
handful of labeled support images, scores every patch by the cosine margin
between the two, and takes local maxima as detections. See the file's own
docstring for the full method.

```bash
# DINOv2 baseline
python scripts/fewshot_detection.py --h5 data/pineapple_960x544.h5

# AM-RADIO backbone (512px, matches DINOv2's 32x32 grid)
python scripts/fewshot_detection.py --h5 data/pineapple_960x544.h5 --encoder radio

# AM-RADIO at 1024px (64x64 grid -- tests whether more tokens fixes
# adjacent-object merging; results say mostly no, see the report)
python scripts/fewshot_detection.py --h5 data/pineapple_960x544.h5 \
    --encoder radio --res 1024 --batch 8 \
    --cache /data/.../fewshot_1024_radio.pt --out reports/fewshot_detection_radio_res1024.json

# AM-RADIO's SAM-flavoured dense-feature adaptor instead of the raw backbone
python scripts/fewshot_detection.py --h5 data/pineapple_960x544.h5 \
    --encoder radio --radio-adaptor sam \
    --cache /data/.../fewshot_512_radio_sam.pt --out reports/fewshot_detection_radio_sam.json
```

Each cache/out pair should be distinct per configuration (encoder, resolution,
adaptor) — reusing one silently overwrites another arm's results.

**Text-derived prototype**, `scripts/fewshot_detection_text_proto.py`: same
detector, but the prototype comes from natural-language captions through
RADIO's SigLIP adaptor instead of labeled patches — a genuine 0-shot arm,
since the prototype never touches an image. Requires `open_clip_torch` (§2).

```bash
python scripts/fewshot_detection_text_proto.py --h5 data/pineapple_960x544.h5
```

**Crop-and-recount refinement**, `scripts/fewshot_detection_refine.py`: an
attempted (and, honestly, unsuccessful — see the report) fix for adjacent
objects merging into one detection, by re-scoring a crop around any
NMS-suppressed near-miss candidate. Needs a RADIO backbone cache from the
first command above already built:

```bash
python scripts/fewshot_detection_refine.py --h5 data/pineapple_960x544.h5
```

## 9. Reports

Two PDFs, both regenerated from JSON/cache artefacts the scripts above
produce — neither script computes anything itself beyond figures and layout.

**`reports/DepthLoRA-RAE_report.pdf`** — RAE baseline, trained stage-1
decoders, few-shot detection (DINOv2 only). Needs
`reports/{baseline_pretrained_rae,stage1_decoders,fewshot_detection}.json`
and `exports/recon_{rgb,depth}/*`, `data/cache/fewshot_448.pt` (see the
script's own docstring for exactly which run each number comes from):

```bash
python scripts/make_report.py
```

**`reports/radio_vs_dino_detection.pdf`** — DINOv2 vs AM-RADIO few-shot
detection, plus the resolution/SAM/text-prototype/crop-refine ablations from
§8. Needs every JSON `fewshot_detection*.py` produces (§8) plus their
`.pt` caches for the qualitative figures:

```bash
python scripts/make_radio_vs_dino_report.py
```

Both take `--force` to regenerate figures that already exist in
`reports/figures/`, and both fail loudly (missing-file error) rather than
silently skipping a section if an upstream JSON isn't there yet — run the
§8 commands first.

## 10. Cluster notes

`slurm/*.sbatch` (git-ignored — paths inside are this-cluster-specific, not
portable) holds the actual job wrappers used to produce every result in the
reports: same `python scripts/...` commands as above, plus `conda activate`,
`HF_HOME`, and `--nodelist`. If you're on the same cluster, copy the pattern;
if not, the plain commands in §4/§7/§8/§9 are everything they run.
