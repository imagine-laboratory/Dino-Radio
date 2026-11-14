
<h1 align="center">
  <span style="color: teal; font-family: Consolas;">Decoding Frozen Vision Representations for Training-Free Few-Shot Pineapple Detection
</h1>

<p align="center">
  <strong>No training. No fine-tuning. No learned detection head.</strong>
</p>



<div align="center">
  <strong>WACV HARVEST Workshop 2027, Applications Track</strong>
  <br><br>

  <a>Manfred&nbsp;Gonzalez-Hernandez</a><sup>1,†</sup> &ensp; <b>&middot;</b> &ensp;
  <a>Danny&nbsp;Xie-Li</a><sup>2</sup> &ensp; <b>&middot;</b> &ensp;
  <a>Fabian&nbsp;Fallas-Moya</a><sup>3</sup> &ensp; <b>&middot;</b> &ensp;
  Camile&nbsp;Lendering<sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  Joaquín&nbsp;Figueira<sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  Erkut&nbsp;Akdag<sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  Giacomo&nbsp;D'Amicantonio<sup>1</sup> &ensp; <b>&middot;</b> &ensp;
  Egor&nbsp;Bondarev<sup>1</sup>

  <sup>1</sup> Eindhoven University of Technology
  <sup>2</sup> University of Luxembourg
  <sup>3</sup> Universidad de Costa Rica

  <sup>†</sup> Corresponding author:
  <a href="mailto:m.gonzalez.hernandez@tue.nl">m.gonzalez.hernandez@tue.nl</a>
</div>

<p align="center">
  <!-- Publication -->
  <a href="https://openaccess.thecvf.com/">
    <img src="https://img.shields.io/badge/WACV-2027-blue.svg" alt="WACV HARVEST Workshop 2027">
  </a>
  <a href="https://github.com/ManfredGonzalez/OD-Fund-D">
    <img src="https://img.shields.io/badge/Status-Accepted-success.svg" alt="Accepted">
  </a>

  <!-- Repository -->

  <!-- License and implementation -->
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg" alt="PyTorch">

  <!-- Dataset -->
  <a href="">
    <img src="https://img.shields.io/badge/Dataset-Pineapple%20Plantation-orange.svg" alt="Dataset">
  </a>
  <img src="https://img.shields.io/badge/Annotations-17.6K-brightgreen.svg" alt="17.6K annotations">
</p>

---

<p align="center">
  <img src="assets/Teaser_WACV-1.png" width="70%" alt="Teaser: a handful of annotated RGB-D support images condition a detector built directly in the feature space of a frozen encoder.">
  <br>
  <em><strong>Figure 1.</strong> Method overview: annotated RGB-D support images condition a detector in the dense feature space of a frozen encoder.</em>
</p>

A handful of annotated support images condition a detector built directly in the
dense feature space of a frozen encoder. The detector never updates a weight: it
reads patch tokens out of DINOv2 or AM-RADIO, turns the support boxes into a
whitened prototype, projects the query onto it, and decodes the resulting score
field into instances with an Otsu threshold whose class count is fitted on the
support set.

On aerial pineapple imagery this reaches **2.8× the IoU F1 of the strongest
evaluated baseline** at 40 support images. Predicted relative depth alone
recovers **92% of the RGB performance** with DINOv2 at K=40, and RGB–depth
fusion reduces counting error for both encoders — a modest, encoder-dependent
gain rather than a uniform one.

This repository also releases the **Pineapple Plantation (PP) dataset**: 4,908
temporally structured aerial RGB frames, of which **1,995 are annotated with
17,609 pineapple bounding boxes**, together with predicted relative-depth maps
and leakage-aware splits.

---

## Table of contents

1. [Results at a glance](#results-at-a-glance)
2. [Install](#install)
3. [**Reproduce the pineapple results from the released split archive**](#reproduce-the-pineapple-results-from-the-released-split-archive) ← start here
4. [Reproduce everything](#reproduce-everything)
5. [How the method works](#how-the-method-works)
6. [Repository layout](#repository-layout)
7. [Where files live](#where-files-live)
8. [Citation](#citation)

---

## Results at a glance

Pineapple, held-out test split, five paired seeds. Every method sees the
*identical* support images for a given seed.

<p align="center">
  <img src="assets/fig_pineapple_main-1.png" width="46%" alt="IoU F1 against support size for RGB, depth, and RGB+D.">
  <img src="assets/fig_pineapple_mae_shots-1.png" width="46%" alt="Counting error against support size.">
  <br>
  <em><strong>Figure 2.</strong> Pineapple test results across support-set sizes: IoU F1 (left) and counting MAE (right) for RGB, depth, and RGB-depth fusion.</em>
</p>

| method | input | IoU F1 @ K=40 | count MAE @ K=40 |
|---|---|---|---|
| **Ours** (DINOv2-B) | RGB | **0.577 ± 0.026** | 1.40 ± 0.26 |
| **Ours** (AM-RADIO) | RGB + D | 0.569 ± 0.021 | **1.19 ± 0.15** |
| PET-DINO | RGB | 0.210 ± 0.023 | 3.16 ± 0.04 |
| GeCo2 | RGB | 0.105 ± 0.004 | 40.14 ± 1.41 |

Qualitative comparison, and the same detector transferred to two public
datasets without any change:

<p align="center">
  <img src="assets/Qualitative_Results-1.png" width="30%" alt="Pineapple qualitative results.">
  <img src="assets/Apple_qualitative-1.png" width="30%" alt="AmodalAppleSize qualitative results.">
  <img src="assets/PhenoBench_qualitative-1.png" width="30%" alt="PhenoBench qualitative results.">
  <br>
  <em><strong>Figure 3.</strong> Qualitative detections on Pineapple (left), AmodalAppleSize (centre), and PhenoBench (right).</em>
</p>

---

## Install

Conda is the only supported environment manager.

```bash
git clone https://github.com/ManfredGonzalez/OD-Fund-D.git
cd OD-Fund-D
conda env create -f environment.yml      # also installs this repo, editable
conda activate odfund
```

Run it from the repository root: the last entry in `environment.yml` is the
relative path `.`, which conda resolves against your current directory.

Then tell the code where things live:

```bash
cp paths.example.yaml paths.local.yaml   # edit it
python -m odfund.paths                   # shows what resolved, and from where
```

`paths.local.yaml` is git-ignored, so one checkout can serve several machines.
Any entry can also be set through an environment variable, which takes
precedence.

### Model weights

**Nothing to download by hand.** Both frozen backbones fetch themselves on
first use:

| backbone | how it arrives | size | cached in |
|---|---|---|---|
| DINOv2-B (with registers) | Hugging Face hub, automatic | ~331 MB | `$HF_HOME`, default `~/.cache/huggingface` |
| AM-RADIO v2.5-B | `torch.hub`, automatic, via RADIO's `hubconf` | ~649 MB | `$TORCH_HOME/hub/checkpoints`, default `~/.cache/torch` |

DINOv2 needs no configuration at all. AM-RADIO needs a **source checkout**
(it is not on PyPI and is loaded through its own `hubconf.py`), then a version
name — not a file:

```bash
git clone https://github.com/NVlabs/RADIO.git ~/RADIO
```

```yaml
# paths.local.yaml
radio_root: /home/you/RADIO
radio_checkpoint: radio_v2.5-b     # a version name; downloads on first use
```

Redirect either cache with `hf_home` / `torch_home` in `paths.local.yaml` if
`$HOME` is small or not shared between cluster nodes. `radio_checkpoint` also
accepts a path to a checkpoint you manage yourself. Details:
[docs/backbones.md](docs/backbones.md).

**Run without AM-RADIO** by passing `--encoders dinov2`; then no checkout and
no RADIO download are needed at all.

**Sanity check, no GPU and no dataset needed** — this rebuilds every figure and
table in the paper from the committed per-seed results, in about a minute:

```bash
pytest tests/          # 17 golden-value regression tests
python analysis/figures.py
python analysis/tables.py
```

---

## Reproduce the pineapple results from the released split archive

**This is the quickest real reproduction, and the one most people want.**

The pineapple dataset is released as ordinary `train/ val/ test/` directories of
PNGs and YOLO labels. You do **not** need the 10 GB packed file — you rebuild an
equivalent one locally in a few minutes.

> **Verified:** following exactly these steps reproduces the published
> pineapple numbers to within ordinary GPU floating-point noise — on the
> same machine and driver used to generate the release, all five seeds and
> all 21 metrics agreed with the stored `fewshot_multiseed_otsu_test.json`
> to within 1e-12. That raw JSON is regenerable but is *not* committed (see
> `.gitignore`); `reports/per_seed_csv/ours_per_seed.csv` is the tracked,
> per-seed record to diff against on a fresh clone. Expect small
> (sub-percent) per-seed differences across different GPUs/driver stacks —
> the aggregate numbers should still land inside the reported ±sd.

### 1. Download

Get `pineapple_splits_only.zip` (1.9 GB) from the dataset folder:

**https://drive.google.com/drive/folders/1qwCKYL6I73P6g1lWUdH5O3QfE5WmM_D6**

```bash
unzip pineapple_splits_only.zip -d ~/data
```

You get:

```
pineapple_splits/
  train/{images,depth,labels}/    1500 frames, 14097 boxes
  val/{images,depth,labels}/       115 frames,   769 boxes
  test/{images,depth,labels}/      155 frames,  1083 boxes
  splits.csv                       one row per frame: split, capture block, session, ...
  README.txt
```

These 1,770 frames are the annotated frames that survive the leakage-aware
split: of the dataset's 1,995 annotated frames (17,609 boxes), 225 fall in the
20-frame buffers discarded at every partition boundary and so belong to no
split.

`images/` is lossless PNG at 960×544, `depth/` is single-channel predicted
relative depth, and `labels/` is YOLO format (`0 cx cy w h`, normalised to the
full frame).

### 2. Pack the splits into the file the code reads

```bash
python -m odfund.data.builders.pineapple_from_splits \
    --splits ~/data/pineapple_splits \
    --out    ~/data/pineapple_960x544.h5
```

Takes a couple of minutes and produces a ~3.7 GB file.

> **Why this is faithful.** The episode draw indexes into the *annotated* rows
> of the train split in ascending order. The archive contains exactly those
> frames, and the builder writes them back in their original order, so seed *k*
> selects the same 40 support images as the published run. The unannotated
> frames the full dataset also carries never enter that draw.

### 3. Point the code at it

```yaml
# paths.local.yaml
data_dir: /home/you/data
cache_dir: /scratch/you/odfund-cache     # tens of GB; put it somewhere roomy
radio_root: /path/to/RADIO               # only needed for the AM-RADIO rows
radio_checkpoint: /path/to/radio-v2.5-b_half.pth.tar
```

DINOv2 downloads itself from the Hugging Face hub on first use. AM-RADIO needs
a source checkout and a checkpoint — see [docs/backbones.md](docs/backbones.md).
**Skip AM-RADIO entirely** by passing `--encoders dinov2` below.

### 4. Run

```bash
python experiments/run_ours.py \
    --config configs/pineapple/ours.yaml \
    --encoders dinov2 \
    --out reports/my_pineapple.json
```

The first run builds the patch-token cache (a few minutes on one GPU); later
runs reuse it. `reports/fewshot_multiseed_otsu_test.json` is the file this
command writes on the machine it was developed on, and it is not committed
(only its extracted per-seed rows are — see below), so compare against the
tracked CSV instead:

```bash
python - <<'EOF'
import csv, json, statistics
mine = json.load(open("reports/my_pineapple.json"))["summary"]["dinov2"]["rgb"]["40"]
rows = [r for r in csv.DictReader(open("reports/per_seed_csv/ours_per_seed.csv"))
        if (r["dataset"], r["encoder"], r["modality"], r["shot"])
           == ("pineapple", "dinov2", "rgb", "40")]
ref_f1 = statistics.mean(float(r["f1"]) for r in rows)
print(f"yours {mine['f1']:.6f}   published {ref_f1:.6f}")
EOF
```

You should see both numbers close to `0.577`, agreeing exactly if run on the
same GPU/driver stack the release was built on, and within ordinary
floating-point noise otherwise.

### Two things that will trip you up

* **Always start from the config.** The bare CLI defaults are *not* the paper's
  settings — `--salience-recall-quantile` defaults to `None` where the paper
  uses `0.15`, which alone drops IoU F1 from 0.577 to 0.185. Use
  `--config configs/pineapple/ours.yaml` and override single flags from there.
* **The detector sees a centre crop.** Frames in the archive are the full
  960×544 with labels relative to that, but inference takes a deterministic
  544×544 crop at `x0 = (960−544)/2 = 208, y0 = 0`. The packing step and the
  loader handle this for you; it only matters if you write your own evaluation.
  The crop also drops boxes whose centres fall outside it, which is why the test
  split's 1083 boxes become 557 in-crop.

---

## Reproduce everything

All three datasets, both baselines, the ablations and the depth control:

```bash
bash experiments/paper.sh
```

or one dataset at a time:

```bash
bash experiments/pineapple.sh    # main result: test split, 5 seeds
bash experiments/ablations.sh    # component ablation + shuffled-depth control
bash experiments/apple.sh
bash experiments/phenobench.sh
```

Every stage skips whatever already has a result, so an interrupted run resumes
by re-invoking the same script. The first run is dominated by building the
patch-token caches.

Dataset downloads and build commands: [docs/datasets.md](docs/datasets.md).
The two external baselines each need their own checkout, environment and
checkpoint; they run as subprocesses so their dependencies never meet ours —
see [docs/baselines.md](docs/baselines.md). Skip them to reproduce only our
numbers.

Then regenerate the paper's artefacts:

```bash
python analysis/export_csv.py    # per-seed CSVs from the result JSONs
python analysis/figures.py       # figures
python analysis/tables.py        # tables
```

---

## How the method works

<p align="center">
  <img src="assets/WACV_pipeline-1.png" width="94%" alt="Pipeline: frozen encoder, whitened support prototype, score field, support-conditioned Otsu decoding.">
  <br>
  <em><strong>Figure 4.</strong> Detection pipeline from frozen feature extraction and prototype whitening to score-field construction and support-conditioned Otsu decoding.</em>
</p>

Four stages, one module each in [`odfund/detector/`](odfund/detector):

| stage | module | what it does |
|---|---|---|
| prototype | `prototypes.py` | support boxes → whitened (Fisher) direction over an area ladder |
| threshold | `otsu.py` | two-class and exact multi-level Otsu |
| decode | `decode.py` | score field → instances, conditioned on the support set |
| score | `metrics.py` | IoU F1, point F1, counting error |

Three design choices carry the result, and each is ablated in the paper:

| flag | paper default | what turning it off does |
|---|---|---|
| `--prototype` | `whitened` | `cosine` uses the plain mean-difference direction |
| `--shrinkage` | `auto` | ratio rule `α = D/(D+n)`; also accepts a float or `ledoit-wolf` |
| `--otsu-classes` | `auto` | fits the class count on support; `2` forces classic Otsu |

Any key in a config is also a command-line flag, and the flag wins:

```bash
python experiments/run_ours.py --config configs/pineapple/ours.yaml \
    --prototype cosine --otsu-classes 2 --out reports/ablation_cosine_c2.json
```

Which frozen readout space you use also matters; the paper sweeps DINOv2-B,
AM-RADIO, and AM-RADIO's four distilled heads:

<p align="center">
  <img src="assets/fig_readout_spaces-1.png" width="46%" alt="IoU F1 by frozen readout space.">
  <img src="assets/fig_modality_gap-1.png" width="46%" alt="IoU F1 gain from RGB and depth fusion over RGB alone.">
  <br>
  <em><strong>Figure 5.</strong> Encoder analysis: IoU F1 across frozen readout spaces (left) and the RGB+D fusion gain over RGB alone (right).</em>
</p>

---

## Repository layout

```
odfund/                 the library — import it, never run it
  paths.py              every machine-specific path, from env or paths.local.yaml
  episodes.py           the paired episode protocol and its statistics
  data/
    h5.py               reader for the packed datasets
    builders/           raw release → one packed HDF5, one module per dataset
  encoders/backbones.py frozen DINOv2 / AM-RADIO, and the patch-token cache
  detector/             prototypes · otsu · geometry · decode · metrics
  baselines/            PET-DINO and GeCo2, each driven in its own interpreter

experiments/            what you actually run
  run_ours.py           our detector (pineapple, PhenoBench)
  run_ours_apple.py     our detector (AmodalAppleSize)
  run_baselines.py      PET-DINO and GeCo2
  *.sh                  resumable drivers, one per dataset, plus paper.sh

analysis/               figures, tables, CSV export, diagnostics
configs/                one directory per dataset
docs/                   backbones · baselines · datasets
tests/                  golden-value regression tests, no GPU or data needed
assets/                 figures used in this README
reports/per_seed_csv/   per-seed results, committed so figures rebuild offline
```

The dependency graph inside `detector/` is acyclic: `geometry`, `otsu` and
`prototypes` are leaves, `decode` builds on `geometry` and `otsu`, and `metrics`
builds on `decode` and `geometry`.

---

## Where files live

Nothing is hardcoded. Each location resolves as environment variable, then
`paths.local.yaml`, then a repo-relative default:

| what | key | environment variable | default |
|---|---|---|---|
| packed datasets | `data_dir` | `ODFUND_DATA_DIR` | `<repo>/data` |
| patch-token caches | `cache_dir` | `ODFUND_CACHE_DIR` | `<repo>/cache` |
| downloaded weights | `hf_home` | `HF_HOME` | Hugging Face default |
| AM-RADIO checkout + checkpoint | `radio_root`, `radio_checkpoint` | `RADIO_ROOT`, `RADIO_CHECKPOINT` | unset |

The **feature cache is the one worth placing deliberately**: it holds patch
tokens for every image at every resolution, runs to tens of GB, is the slowest
thing to produce and the cheapest to recreate. Cache *file names* are fixed, so
pointing a run at a directory that already holds them reuses that cache instead
of rebuilding it.

`--cache-dir` and `--h5` override per run. A **relative** `--h5` resolves inside
`data_dir`, so `--h5 pineapple_960x544.h5` works from any directory.

No weights are stored in this repository.

---

## Final notes

* **Nothing is trained.** There is no optimiser anywhere in `odfund/`. The only
  fitted quantities are the prototype, the Otsu class count and the acceptance
  thresholds, all estimated from the support boxes of the episode being
  evaluated.
* **Episodes are paired.** For a given seed every method — ours and both
  baselines — sees the identical support images, because the draw depends only
  on the capture-block table and the seed. Differences are measured within seed.
* **Blocks, not frames.** Episodes draw whole capture blocks, so near-duplicate
  frames of one physical scene cannot straddle the support/query boundary.
* **Test split.** Pineapple results are on the held-out test split; `val` was
  used during development only.

---

## Citation

```bibtex
@inproceedings{gonzalez2027frozen,
  title     = {From Frozen Features to Field Detections: Few-Shot Agricultural
               Object Detection with RGB and Depth},
  author    = {Gonzalez Hernandez, Manfred},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV),
               Applications Track},
  year      = {2027}
}
```

Released under the [MIT License](LICENSE).
