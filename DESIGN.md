# DepthLoRA-RAE — design notes

Joint RGB + Depth + Label generation in a Representation-Autoencoder latent,
on the pineapple aerial dataset.

---

## 1. What the data is, and what it forces

| | |
|---|---|
| Frames | 4908 paired RGB + depth, 1920×1088, aspect 30:17 |
| RGB | drone video frames over a pineapple field, nadir view |
| Depth | monocular relative depth, **uint8, per-image normalised**, brighter = nearer |
| Boxes | 17609 over **1995 frames only** (40.6%), one class, median 215×207 px |
| Objects/frame | median 8, max 29 |

Three facts drive every decision below.

**(a) The frames are video, so a random split is meaningless.** 21% of frames
have a near-duplicate elsewhere in the set (thumbnail correlation ≥ 0.5); 16
frames have an essentially identical twin. A uniform random split puts a frame
in train and its twin in test — measured max train↔test correlation of a random
split is **0.992**. Every number you'd then report — PSNR, FID, mAP — measures
memorisation. Handled in §2.

**(b) The depth is *derived from* the RGB.** It is a monocular estimate, so it
is a deterministic function of the image. Whatever it contains is, in the
information-theoretic sense, already in the RGB. This is the single most
important fact for the architecture, and §4 is about taking it seriously rather
than assuming depth needs its own latent capacity.

**(c) Boxes are also a deterministic function of the image.** There is one
correct box set per frame. So the box channel does not need latent capacity
either — it needs a decoder head. §5.

Two consequences worth stating up front, because they cap what the results can
mean:

- Per-image depth normalisation means gray value 128 is a *different physical
  depth in every frame*. Fine for learning the marginal distribution, useless
  for anything metric. If you can re-run the depth estimator with a metric head
  (Depth Anything V2 metric, UniDepth) or at least a shared scale, the depth
  channel becomes a far more defensible contribution. Not a blocker; do flag it
  in the paper.
- Effective sample size is far below the frame count: after the leak-free split
  (§2) training has 3536 frames drawn from 67 independent capture blocks. That
  is small. Plan for a small DiT and heavy augmentation, not a DiT-XL.

---

## 2. Splits — blocked by capture order, leak-audited

`scripts/make_splits.py`.

The frames are drone video, so the split is by **capture order**, not by frame
and not by image similarity.

An earlier version grouped frames by thumbnail correlation. That was wrong in a
way that hid itself: the descriptor is not translation invariant, so a 24 px pan
(96% image overlap) drops its correlation from 1.00 to **0.19**, and the audit
used the same descriptor, certifying its own blind spot. 94% of test frames sat
within 2 capture positions of a train frame.

Phase correlation -- which *is* translation invariant -- puts the overlap at
peak-to-noise 27.2 for adjacent frames, 11.1 at +5, and 3.9 at +20 against a 3.5
floor. So `scripts/make_splits.py` now:

1. recovers capture order from archive mtime (2 s resolution, 2558 distinct
   stamps over 4908 frames) and cuts it into 9 sessions at gaps > 5 min;
2. splits each session into contiguous 60-frame blocks and assigns whole blocks,
   balancing total and annotated counts;
3. **discards a 20-frame buffer at every cross-split boundary**, which is where
   overlap reaches the noise floor;
4. drops val/test frames whose thumbnail matches a train frame at >= 0.5 --
   cross-session revisits of the same patch, the one thing capture order cannot
   see and thumbnails can.

| split | frames | % | annotated | boxes | blocks | sessions |
|---|---|---|---|---|---|---|
| train | 3536 | 72.0% | 1500 | 14097 | 67 | 9 |
| val | 381 | 7.8% | 115 | 769 | 10 | 5 |
| test | 346 | 7.0% | 155 | 1083 | 9 | 5 |
| *dropped* | *645* | *13.1%* | *225* | *1660* | — | — |

Audit (`VERDICT: PASS`):

| | blocked split | frame-level random |
|---|---|---|
| min capture distance train↔test | **21** (> buffer 20) | 1 |
| min capture distance train↔val | **21** | — |
| max thumbnail sim train↔test | 0.494 | — |
| test frames with train sim ≥ 0.5 | **0** | 96 |

13.1% of frames are discarded to buy that separation. Raise `--val-frac` /
`--test-frac` to compensate, or `--block-size` to trade eval diversity against
waste.

**Use KID, not FID.** With 346 test frames FID is severely biased and its
ranking is unstable; KID is unbiased at small N. Report generative quality
against the full real set as reference and say so.

---

## 3. The dataset file

`data/pineapple_960x544.h5`, 10.27 GB (down from 15.4 GB of zips, losslessly).

Stored at exactly half resolution via `PIL.Image.reduce(2)` — an exact 2× box
average, so no resampling kernel, no ringing, no aspect change. 960×544 is not
arbitrary: the largest square crop it supports (544×544) still spans the full
frame height, and 544 → 256 is a downsample. Training at 256 or 512 from this
file is pixel-identical to cropping the original 1088-tall frames.

```
rgb        (4908, 544, 960, 3) uint8      thumb      (4908, 36, 64) uint8
depth      (4908, 544, 960)    uint8      split      (4908,) S5  train/val/test/drop
boxes      (17609, 4) float32  cxcywh     group/block (4908,) int32  block id
capture_pos (4908,) int32                 session    (4908,) int32
box_start/box_count (4908,)    CSR index  has_labels (4908,) bool
```

`has_labels` **must** gate the box losses. The 2913 frames without annotations
were never annotated — they are not verified-empty images, and training a box
head against a blank target on them would teach the model that most of the
field contains no pineapples. See §7 for the pseudo-label fix.

Augmentation (`src/data/pineapple.py`): random square crop from the 960×544
frame (416 px of horizontal freedom), plus the **full dihedral group of 8** —
nadir aerial imagery has no canonical up, so flips *and* 90° rotations are
label-preserving. Boxes and depth are transformed consistently; boxes whose
centre leaves the crop, or that lose more than 65% of their area, are dropped.

---

## 4. Depth: which arms to run, and what decides between them

Your proposal is to LoRA the frozen DINO/RADIO encoder so the same backbone
encodes depth, then fuse the two latents more cleverly than concatenation. I
think that is the right instinct, and fact (b) says exactly where it leads.

Let `z_r = E(rgb)` and `z_d = E_LoRA(depth)`, each 256 tokens × 768 (DINOv2-B at
256 px).

**Arm 0 — control: no depth encoder at all.** Freeze the encoder, take `z_r`
only, and add a depth head to the decoder. Trains on RGB alone.

**Arm 1 — your baseline: LoRA depth encoder + channel concat.** `z = [z_r ; z_d]`,
1536 channels. Simple, doubles the flow model's input width.

**Arm 2 — your "interesting mixing": residual fusion.** Predict depth from RGB
with a small learned map `g(z_r)`, and give the latent only the part that
prediction misses:

```
z = [ z_r ; P(z_d − g(z_r)) ]      P: 768 → k channels,  k ≪ 768
```

Sweep k ∈ {0, 8, 16, 32, 64, 128, 768} and plot depth reconstruction against k.
**This sweep is the paper.** It measures, in channels, how much of the depth
map is *not* already in the DINO representation. Given that DINOv2 features
linearly probe depth well, and that this depth was itself produced by a
monocular network from this exact image, I expect the curve to be nearly flat —
i.e. k = 0 (which is Arm 0) does almost as well as k = 768 (which is Arm 1).

If that is what happens, the headline is strong and clean:

> **Depth and labels are free.** They need no latent capacity, no change to the
> flow model, and no change to the sampler — only decoder heads. The LoRA depth
> encoder is what proves it, by supplying the k = 768 upper bound the free
> version is measured against.

If instead k needs to be large, that is also a real result — it says the RAE
latent discards geometry, which is a genuine criticism of RAE and equally
publishable. Either way the experiment is informative, which is why it is worth
running before building anything more elaborate.

**Arm 3 — cross-attention fusion** (`z_joint = Fuse(z_r, z_d)`, output the same
size as `z_r`, trained so both modalities decode from it) is the elegant
version of "mix rather than concatenate". Worth running, but note it can only
ever match Arm 2 at k = 0 while costing more, unless Arm 2's sweep shows depth
genuinely needs capacity. Run it *after* the sweep, not before.

Practical notes:

- **Start with DINOv2-B, not RADIO.** RAE ships a pretrained ViT decoder for
  DINOv2 (`artifacts/decoders/dinov2-b` in MM-FM); there is none for RADIO. With
  2028 independent scenes you cannot train a decoder from scratch, so the
  pretrained decoder is not optional. RADIO is a good second arm later — its
  SAM-derived edge precision should help box localisation specifically — but it
  costs you a decoder-training run.
- To feed a 1-channel depth map to a 3-channel patch embed, replicate to 3
  channels. LoRA the attention and MLP projections; leave the patch embed frozen.
- Arms 1–3 need the LoRA'd encoder at *inference* to produce `z_d`. Arm 0 does
  not. For the "detect on real images" use case (§6) that difference matters:
  at test time you have RGB and nothing else.

Your two stated settings map onto this as: "fine-tune for depth only" ≈ Arm 1
with the RGB reconstruction loss switched off (tests whether the DINO prior
transfers to depth-as-an-image at all), and "fine-tune for both" ≈ Arm 1 or 2
with both losses. Both are worth having, but **run Arm 0 first** — without it,
neither number is interpretable.

---

## 5. Labels: render boxes into channels

The question was how to generate `L` alongside RGB and D without few-shot
tricks. The answer that makes everything else fall out: **stop treating boxes
as a set and render them into dense maps**, so they are just more image
channels.

The decoder emits 7 channels at full resolution:

| channels | content | loss |
|---|---|---|
| 3 | RGB | L1 + LPIPS (+ GAN, as RAE) |
| 1 | depth | L1 + gradient/edge term |
| 1 | centre heatmap | penalty-reduced focal, masked by `has_labels` |
| 2 | log w, log h | L1 on the size mask, masked by `has_labels` |

Boxes come back out by local-maximum extraction + IoU NMS on the decoded
heatmap (`decode_boxes`). This buys three things at once:

1. **Generation**: sample `z` → decode → RGB, depth, and a box set. Consistent
   by construction, because they come from one latent.
2. **Detection on real images**: encode a real frame → decode → boxes. The model
   *is* a detector, with no separate detection head trained on top.
3. **Zero cost to stage 2.** The latent, the DiT, the sampler, the normalisation
   stats — all unchanged. This is why it is worth preferring over any scheme
   that gives boxes their own tokens.

### The blob width is not a free parameter

`scripts/sweep_heatmap.py` measures render → band-limit → decode, i.e. what
survives the latent's spatial resolution. Result on val (150 annotated frames,
IoU 0.5 matching):

| centre blob | clean F1 | 16×16 grid F1 | 32×32 grid F1 |
|---|---|---|---|
| CenterNet standard | 1.000 | **0.000** | 0.007 |
| proportional σ=0.15·wh | 1.000 | 0.465 | 0.894 |
| **proportional σ=0.20·wh** | 1.000 | 0.618 | **0.940** |
| proportional σ=0.25·wh | 1.000 | 0.678 | 0.903 |
| proportional σ=0.30·wh | 1.000 | 0.712 | 0.796 |

**The standard CenterNet representation is unusable here.** Its blobs are ~8 px
in a 256 px image — smaller than one 16 px token cell — and are annihilated by
the bottleneck. Anyone who reaches for CenterNet targets by default will get a
box branch that trains fine and produces nothing on generated samples, and will
have a bad week finding out why.

Elliptical blobs scaled to the object (σ = 0.20 × box size, the default in
`src/data/pineapple.py`) round-trip at F1 0.94 on a 32×32 grid, and losslessly
(F1 1.000, IoU 0.98) with no band limit. Localisation
does not suffer from the wider blob — taking the argmax of a broad smooth peak
is matched filtering, and is *more* robust to decoder noise than a spike.

**This sets the RAE input to 512×512** — which RAE resizes to 448 internally and
DINOv2's patch-14 turns into a 32×32 = 1024 token latent — rather than the 256 →
224 → 16×16 = 256 tokens RAE ships with. At 16×16 the box branch is marginal
(F1 0.72 at best). `PineappleH5` defaults to `size=512`; `sweep_heatmap.py`'s
`grid32` column is the operative one.

Two costs come with it:

* **Scale augmentation nearly disappears.** Crops must be ≥ 512 px or they get
  upsampled, and the stored frame is 544 tall, so the crop side varies only over
  [512, 544] — a 1.06× scale range against 2.1× at size=256. `min_crop_scale`
  now defaults to `size / 544` and raises if given anything smaller. Translation
  (448 px horizontally) and the dihedral group are unaffected, and a
  fixed-altitude flight has little natural scale variation, but it is a real
  reduction. Rebuilding the HDF5 at full 1920×1088 (~41 GB) would restore it.
* **Stage 2 gets 4× the tokens** on a dataset with ~2000 independent scenes. The
  flow model may prefer the smaller latent even where the decoder does not, so
  keep 256 runnable — it is one argument — and compare.

The band-limit proxy is pessimistic (a trained decoder has 768 channels per cell
and the RGB image to lean on), so re-measure once the decoder exists rather than
treating 16×16 as settled.

---

## 5b. Label efficiency: prototypes instead of full supervision

The proposal: rather than supervising the box branch from all 1635 annotated
training frames, take DINO patch features at annotated pineapple centres as a
support set, score patches by similarity to it, and treat high-similarity
regions as pineapples — refreshing the support features periodically as the
model fine-tunes.

**Why it fits here better than it might look.** The box target is already a
*centre heatmap* (§5), and a patch-similarity map is precisely "how
pineapple-crown-like is this location". The two are the same object. So the
similarity map can serve directly as a soft target for the heat channel on
unannotated frames — no separate detector, no format conversion, no
pseudo-labelling pipeline. That is strictly more elegant than the YOLO
pseudo-label step in §7, and it should replace it if it performs.

**Four corrections before building it.**

1. **The refresh loop is a no-op when the encoder is frozen.** In Arm 0 — the
   arm being run first — DINO's weights never move, so re-extracting support
   features every X epochs returns bit-identical vectors. The refresh only means
   anything in the LoRA arms, where features do drift. Conversely, in those arms
   the refresh becomes *mandatory*, not optional: a cosine threshold calibrated
   against pre-LoRA features is meaningless once the features have moved.

2. **Similarity to positive prototypes alone will over-fire.** Leaf texture is
   everywhere and is not far from crown texture in feature space. Score with the
   *margin* against background prototypes (`sim_pos − sim_bg`) rather than
   `sim_pos`. Costs one extra mean vector.

3. **Prototypes are a nearest-class-mean classifier, i.e. the weakest linear
   model available.** With thousands of positive patches, a logistic regression
   on the same frozen features is strictly more general and equally cheap. The
   interesting question is the crossover: prototypes should win in the
   handful-of-labels regime where a probe overfits, a probe should win above it.
   `scripts/probe_labels.py` measures where that crossover falls.

4. **Sample the support set by scene, not by frame.** Drawing 10 annotated
   frames uniformly pulls several near-duplicates out of the same large scene
   and reports a "10 label" result that really used three viewpoints. The scene
   ids from §2 are in the HDF5 for exactly this.

**Two label-free signals worth folding in.** The question was "or any other way
to identify where the pineapples are while using as few labels as possible":

- **Depth.** Crowns sit nearer the camera than the surrounding canopy, and this
  is plainly visible in the depth channel. Local prominence of depth (depth
  minus a blurred copy) is a pineapple detector that uses *zero* labels, and it
  is thematically perfect — the depth channel we are modelling anyway starts
  paying for itself. Measured as its own arm in `probe_labels.py`.
- **Dihedral consistency.** The 8-element flip/rotation group is exactly
  label-preserving on this data (verified to 1e-6 in `render_targets`). So on
  *unannotated* frames you can require the predicted heatmap to be equivariant
  under it. That is a free, well-founded semi-supervised loss in the Π-model
  family, needs no labels and no prototypes, and it composes with everything
  above.

The honest framing for the paper is not "we avoided labels" — 1995 annotated
frames is not a few-shot regime. It is **"how few box labels do you need, given
a strong frozen prior and a generative model?"** That is the question that
matters in agriculture, where annotation is the binding constraint, and it is
what the label-efficiency curve answers.

### What the measurement actually said

`scripts/probe_labels.py`, frozen DINOv2-B, 32×32 patch grid at 448 px, scored
on val by centre localisation (a hit lands inside an annotated box).

**Instance separation dominated everything else.** The peak-separation radius
turned out to be worth more than the choice of classifier or the number of
labels: at 0.6× the median object size F1 is 0.740, at 1.0× it is **0.834**
(R 0.853, P 0.817, count MAE 1.40 against a median of 8 objects per frame).
Every number in a first pass was depressed by ~0.09 F1 purely from letting two
peaks through per pineapple. Tuned on val — report test numbers from a val-tuned
value, not a test-tuned one.

**The label-efficiency curve is flat** (mean of 3 seeds, support sets drawn by
scene; F1 / count-MAE):

| support frames | proto-pos | proto-margin | linear | linear+depth |
|---|---|---|---|---|
| 1 | 0.672 / 3.13 | **0.823** / 1.59 | 0.818 / 1.59 | **0.828** / 1.45 |
| 2 | 0.691 / 2.77 | 0.830 / 1.52 | 0.837 / 1.37 | **0.841** / 1.29 |
| 10 | 0.698 / 2.84 | 0.834 / 1.53 | **0.848** / 1.24 | 0.845 / 1.33 |
| 100 | 0.700 / 2.79 | 0.839 / 1.42 | **0.847** / 1.19 | 0.845 / 1.24 |
| all 1635 | 0.686 / 2.97 | 0.837 / 1.44 | **0.855** / 1.12 | 0.847 / 1.17 |
| *depth only, 0 labels* | | | | *0.306 / 7.63* |

Going from **one** annotated frame to all 1635 buys +0.014 F1 for proto-margin
and +0.037 for the linear probe. Count error goes 1.45 → 1.12 objects per frame,
against a median of 8.

This does *not* mean one label is enough to build a detector. It means
**prototype and linear scoring on frozen features saturate almost immediately**,
and the residual error is an instance-separation and resolution problem that more
labels cannot fix. A supervised head with real capacity should go past this
ceiling; the flat curve is a statement about the method, not about the task.

Three of the predicted effects show up cleanly in the table: the margin against
background prototypes is worth ~0.14 F1 over positive-similarity alone at every
support size; the prototype/probe crossover falls exactly at 2 frames
(prototypes win at 1, the probe wins from 2 on); and depth helps in the
low-label regime (+0.010 F1 and −0.14 count error at 1 frame) then stops
mattering once there are enough labels to fit the probe properly.

**Qualitatively** (`scripts/viz_probe.py`) the similarity map is clean — it
lights up on crowns and almost nowhere else. The failures are adjacent
pineapples merging into one blob and small or edge-clipped objects, which is
exactly what the min-distance sweep implies and is another argument for a finer
grid.

**So use it for what it is good at.** The precision/recall curve is very
tunable:

| score quantile | recall | precision |
|---|---|---|
| 0.90 | 0.972 | 0.549 |
| 0.94 | 0.853 | 0.817 |
| 0.99 | 0.430 | 0.815 |

At a high threshold this is a high-precision, moderate-recall detector, which is
exactly the right shape for **pseudo-labelling the 2913 unannotated frames** at
essentially zero cost — replacing the YOLO step in §7. It should *not* replace
supervised training of the heat head on the 1635 annotated frames, because that
head can learn the instance separation the prototype scorer cannot.

---

## 5c. Baseline: pretrained RAE, zero-shot, on our test set

Numbers every fine-tuning run has to beat, at the same N and protocol. Produced
by RAE's own `src/stage1_sample_ddp.py`, unmodified, on
`configs/stage1/pretrained/DINOv2-B_512.yaml` (DINOv2-B encoder, ViT-XL decoder,
tau 0.8, 512 px → 448 → 32×32 tokens). Inputs exported by
`scripts/export_for_rae.py`, so the pixels are byte-identical to what
`PineappleH5` serves. Metrics from `scripts/eval_recon.py`. 346 test frames.

| | PSNR (dB) | SSIM | LPIPS | KID | rFID |
|---|---|---|---|---|---|
| RGB | 16.59 ± 0.11 | 0.417 | 0.217 | 0.0174 | 40.6 |
| Depth (replicated to 3ch) | **22.83 ± 0.14** | **0.836** | **0.140** | 0.0093 | 22.5 |

Measured on the 346-frame leak-free test split (§2). Earlier numbers in this
repo's history (RGB 15.45, depth 22.56) were on the old leaky 491-frame split
and are not comparable. rFID at N=346 is bias-dominated and must never be compared to RAE's published
rFID-50k of 0.57 — only to another run at this same N and protocol.

**The low RGB PSNR is not a failure of reconstruction.** The images come back
structurally faithful; two separable effects sink the pixel metric:

* *Fine-edge displacement, worth ~5 dB.* Blur both images by 8 px and PSNR goes
  15.55 → 20.66. The scene is almost entirely thin high-contrast leaf blades, so
  nearly every pixel lies on an edge and a 1-2 px displacement destroys PSNR
  while barely touching perceptual quality. **PSNR is a weak metric on this
  texture class; rank runs by LPIPS/SSIM.**
* *A systematic green bias from the ImageNet prior.* Mean shift R −1.86, G
  +6.34, B −1.06, and saturation 1.34× the original — grey-blue pineapple
  foliage is pulled toward saturated ImageNet green. A decoder-side domain gap,
  and the most obvious thing for fine-tuning to fix first.

**Depth reconstructs far better than RGB** — +7 dB PSNR, more than double the
SSIM — from a decoder that has never seen a depth map. Depth is smooth and
low-frequency, so it sits comfortably inside what a 32×32 latent carries and has
no high-frequency texture to displace. This is evidence in the direction of Arm
0 (§4): the frozen DINOv2 latent already carries depth well enough for a generic
decoder to read it out. It does not settle the question — that needs the actual
k-sweep — but it sets a high bar for the LoRA depth encoder to justify itself.

---

## 5d. Stage 1 implementation notes

`scripts/train_stage1.py` trains either decoder against RAE's recipe:
phased losses, adaptive GAN weight at the output layer, EMA 0.9978, cosine LR
with warmup, separate critic optimiser, and a discriminator step that
re-forwards under `no_grad` with the fake quantised to uint8 levels first.

| phase | terms | RAE |
|---|---|---|
| 1 | L1 + LPIPS | step 0 |
| 2 | + discriminator *updates* (critic learns, decoder does not see it) | epoch 6/16 |
| 3 | + adversarial gradient on the decoder | epoch 8/16 |

**Boundaries are fractions of total steps, not epochs.** RAE's 16 epochs over
ImageNet-1k is ~40k steps; 16 epochs over 3926 pineapple frames is ~2k, which
would be a completely different schedule. Defaults are RAE's exact ratios
(0, 6/16, 8/16); absolute step overrides exist. The script prints the resolved
table at startup.

### Three things that must match RAE exactly, all found by testing

Verified by reproducing RAE's own zero-shot number through our pipeline:
**15.415 dB against their 15.451** on the same 346 test frames.

1. **`Dinov2withNorm(normalize=True)` deletes the learned affine from DINOv2's
   final LayerNorm** (`RAE/src/stage1/encoders/dinov2.py`). Every released RAE
   decoder was trained on affine-free tokens; feeding plain `last_hidden_state`
   costs **2.4 dB**. This is the dangerous one — a from-scratch conv decoder
   would silently adapt to the wrong latent and win the comparison for a
   spurious reason. `RGBDRae(normalize_tokens=True)` replicates it.
2. **No sigmoid on the ViT head.** `RAE.decode` ends with
   `x_rec * encoder_std + encoder_mean`; the head emits ImageNet-normalised
   values. Squashing them instead costs ~0.3 dB. New channels beyond RGB have no
   such history and do get a sigmoid.
3. **The ViT head is therefore unbounded** and lands outside [0, 1] (observed
   [-1.57, 1.58]). torchmetrics' LPIPS rejects that outright where RAE's
   vendored taming copy silently accepts it, so the LPIPS input is clamped —
   L1 still sees the raw output and remains what pulls saturated pixels back.
   `oob_frac` is logged to keep an eye on it.

### Running it

```bash
python scripts/train_stage1.py --decoder conv --steps 20000 --batch 8
python scripts/train_stage1.py --decoder vit  --steps 20000 --batch 2 \
    --pretrained ../RAE/models/decoders/dinov2/wReg_base/ViTXL_n08_i512/model.pt
```

Conv is 22.6M params at 4.7 it/s (batch 4, 10.9 GB); ViT-XL is 417M at 3.5 it/s
(batch 2). **Run both.** Swapping architecture *and* fine-tuning at once
confounds "convolutional beats ViT" with "trained on pineapples beats
ImageNet"; the vit arm is the control that separates them.

Watch `d_acc`. Pinned at 1.0 means the critic trivially wins and the adversarial
gradient is degenerate — push `--disc-upd-frac` later if so.

Substitutions from RAE: LPIPS is torchmetrics' VGG variant rather than the
vendored taming copy (same network, same [-1, 1] convention), and the default
critic is a spectral-norm PatchGAN because `DinoDisc` needs a checkpoint that is
not downloaded (`--disc dino` once it is).

---

## 6. Two things this buys you that are worth the paper

**Self-consistency as the headline metric.** The obvious evaluation of joint
generation is weak (FID on the RGB channel, eyeballing the rest). The strong one
is to check the model against *independent* judges of its own output:

- run an off-the-shelf detector (YOLO trained on the 1995 annotated frames) on
  each **generated** RGB, and compare its boxes to the boxes the model generated
  in its own label channel;
- run the same monocular depth estimator that produced the training depth on
  each generated RGB, and compare to the generated depth channel.

High agreement means the joint distribution is genuinely coherent rather than
three channels that happen to co-occur. Both metrics are cheap, need no human,
and are exactly what a reviewer will ask for.

**Generative detection with calibrated uncertainty.** If you do give the label
branch a small residual latent block (§4, Arm 2 applied to `L` instead of `D`),
then at test time you can *sample* it conditioned on `z_r` — giving a
distribution over box sets for a real image, not a point estimate. Twenty
samples give you per-detection agreement frequency, which is a calibrated
confidence that a normal detector's softmax does not provide. This is, as far as
I know, novel, and it is a natural fit for agricultural counting where you want
an interval on the yield estimate, not a number.

If you want that, keep the latent **block-structured** (`[z_r ; z_d_res ; z_l_res]`)
rather than fusing everything into one tensor: block structure is what lets you
condition on some blocks and flow-match the rest, which also gives you
layout-controlled generation (draw boxes → get an image with pineapples there)
for free.

---

## 7. Stages

0. **Pseudo-label the 2913 unannotated frames.** Train YOLO on the 1635
   annotated train frames, predict on the rest, keep high-confidence boxes with
   a lower loss weight. Without this the box head sees 40% of the data and the
   generated heatmaps are unconstrained on the rest. This also gives you the
   independent detector needed for §6 and the mAP baseline — do it first.
1. **Decoder fine-tune.** Start from the pretrained RAE ViT decoder, fine-tune on
   our data. Arms per §4. Four things about MM-FM's RAE to get right:

   * **`encoder_input_size` must be 448, not the shipped 224.** `rae.py:159`
     bicubic-resizes *every* input to that size, so feeding 512 px crops to the
     stock config silently downsamples them to 224 and still yields 256 tokens.
     Setting 448 propagates correctly: `base_patches` → 1024, and
     `decoder_output_size = patch_size × √base_patches` → 512.
   * **Assert the latent and the decoder agree.**
     `GeneralDecoder.interpolate_latent` (`decoder.py:613`) returns early only
     when `l == self.num_patches`; otherwise it *bilinearly resizes the latent
     to whatever the decoder was built for* and carries on without error. A
     decoder constructed for 256 patches fed a 1024-token latent therefore emits
     a 256 px image silently. Check it once at init rather than discovering it
     in a loss curve.
   * **Do not widen `config.num_channels` to 7.** `RAE.decode` finishes with
     `x_rec * encoder_std + encoder_mean`, a 3-channel ImageNet de-normalisation
     that would corrupt the depth/heat/size channels. Add a separate zero-init
     aux head, `Linear(decoder_hidden, patch² × 4)` with its own unpatchify, and
     leave the pretrained RGB head alone.
   * **Skip the checkpoint's `decoder_pos_embed`.** It is `(1, 257, D)` and will
     not load into `(1, 1025, D)`. No loss: the embeddings are fixed 2D sin-cos
     and `initialize_weights(num_patches)` regenerates them correctly for a 32×32
     grid, so this extrapolates analytically rather than needing interpolation.
2. **Flow matching** on the normalised latents. Small DiT (S/B). ~2000
   independent scenes — expect to need strong augmentation and early stopping,
   and do not be surprised if DiT-XL is worse than DiT-B.
3. **Eval** per §6, plus reconstruction (PSNR/LPIPS on RGB, AbsRel/δ1 on depth,
   mAP on decoded boxes vs the YOLO baseline).

---

## 8. Open questions

1. **Are the 2913 unannotated frames "not annotated" or "annotated as empty"?**
   The CSV only holds rows for boxes, so an empty `.txt` and a missing `.txt`
   are indistinguishable in it, and the original label directory is not on the
   backup drive. Every frame I have looked at contains visible pineapples, so I
   have assumed *not annotated* throughout and gated the box losses on
   `has_labels`. If they are in fact verified-empty, the pseudo-labelling step
   in §7 is wrong and should be dropped. This is the one thing I could not
   resolve from the data.
2. Metric vs per-image-normalised depth (§1) — worth regenerating if cheap.
3. 256 vs 512 RAE input — §5 argues 512; confirm against a trained decoder.
