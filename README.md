# Support-Conditioned Otsu Few-Shot Detection

Training-free few-shot object detection with frozen vision foundation models.

The detector never updates a weight. It reads patch tokens out of a frozen
backbone (DINOv2-B or AM-RADIO), turns a handful of support boxes into a
whitened prototype, projects the query onto it, and decodes the resulting score
field into instances with an Otsu threshold whose class count is fitted on the
support set.

---

## Quick start

```bash
git clone https://github.com/ManfredGonzalez/OD-Fund-D.git && cd OD-Fund-D
conda env create -f environment.yml   # also installs this repo, editable
conda activate odfund

cp paths.example.yaml paths.local.yaml   # then edit it
python -m odfund.paths                   # check what resolved, and from where
```

`paths.local.yaml` is git-ignored and holds every machine-specific location, so
one checkout serves several machines. Any entry can also be set through its
environment variable, which takes precedence.

To rebuild every figure and table in the paper from the committed per-seed
results -- no GPU, no datasets, about a minute:

```bash
python analysis/figures.py
python analysis/tables.py
```

To reproduce the results themselves, see [Reproducing the paper](#reproducing-the-paper).

---

## Layout

```
odfund/                 the library -- import it, never run it
  paths.py              every machine-specific path, from env or paths.local.yaml
  episodes.py           the paired episode protocol and its statistics
  data/
    h5.py               reader for the packed datasets
    builders/           raw release -> one packed HDF5, one module per dataset
  encoders/
    backbones.py        frozen DINOv2 / AM-RADIO, and the patch-token cache
  detector/
    prototypes.py       plain, area-pyramid and whitened (Fisher) prototypes
    otsu.py             two-class and exact multi-level Otsu
    geometry.py         peaks, boxes, matching, precision/recall
    decode.py           score field -> instances, conditioned on the support set
    metrics.py          episode evaluation and support-fitted thresholds
  baselines/            PET-DINO and GeCo2, each driven in its own interpreter

experiments/            entry points -- what you actually run
  run_ours.py           our detector (pineapple, PhenoBench)
  run_ours_apple.py     our detector (AmodalAppleSize)
  run_baselines.py      PET-DINO and GeCo2
  *.sh                  resumable drivers, one per dataset, plus paper.sh

analysis/               figures, tables, CSV export, diagnostics
configs/                one directory per dataset
docs/                   backbones, baselines, datasets
paper/                  LaTeX sources, tables and figures
reports/                results; per-seed CSVs live in reports/per_seed_csv
```

The dependency graph inside `detector/` is acyclic: `geometry`, `otsu` and
`prototypes` are leaves, `decode` builds on `geometry` and `otsu`, and `metrics`
builds on `decode` and `geometry`.

---

## Reproducing the paper

### 1. Data

See [docs/datasets.md](docs/datasets.md) for download links and the build
command for each dataset. Every dataset is packed into one HDF5 file carrying
images, depth, boxes, splits and capture blocks.

> The pineapple dataset is being prepared for public release; the download link
> will be added to [docs/datasets.md](docs/datasets.md).

### 2. Backbones

DINOv2 is pulled from the Hugging Face hub automatically. **AM-RADIO needs a
source checkout and a checkpoint** — it is loaded through its own `hubconf.py`
and is not on PyPI. See [docs/backbones.md](docs/backbones.md), then set
`radio_root` and `radio_checkpoint`.

### 3. Baselines (optional)

PET-DINO and GeCo2 each need their own checkout, environment and checkpoint;
they are invoked as subprocesses so their dependencies never meet ours. See
[docs/baselines.md](docs/baselines.md). Skip this to reproduce only our numbers.

### 4. Run

```bash
bash experiments/paper.sh          # everything, in order
```

or one dataset at a time:

```bash
bash experiments/pineapple.sh      # main result: test split, 5 seeds
bash experiments/ablations.sh      # component ablation + shuffled-depth control
bash experiments/apple.sh
bash experiments/phenobench.sh
```

Every stage skips whatever already has a result, so an interrupted run resumes
by re-invoking the same script. The first run is dominated by building the
patch-token caches; later runs reuse them.

### 5. Tables and figures

```bash
python analysis/export_csv.py      # per-seed CSVs from the result JSONs
python analysis/figures.py         # paper figures
python analysis/tables.py          # paper tables
python analysis/spaces_tables.py --dataset all
```

---

## Where things are stored

Three locations are configurable, and none of them is baked into the code.
Each is resolved as environment variable, then `paths.local.yaml`, then a
repo-relative default:

| what | key | environment variable | default |
|------|-----|----------------------|---------|
| packed datasets | `data_dir` | `ODFUND_DATA_DIR` | `<repo>/data` |
| patch-token caches | `cache_dir` | `ODFUND_CACHE_DIR` | `<repo>/cache` |
| downloaded weights (DINOv2) | `hf_home` | `HF_HOME` | HF default |
| AM-RADIO checkout + checkpoint | `radio_root`, `radio_checkpoint` | `RADIO_ROOT`, `RADIO_CHECKPOINT` | unset |

The **feature cache is the one worth placing deliberately**: it holds patch
tokens for every image at every resolution, runs to tens of GB, is the slowest
thing to produce and the cheapest to recreate, so it usually belongs on scratch
rather than beside the code. Cache *file names* are fixed, so pointing a run at
a directory that already holds them reuses that cache instead of rebuilding it.

Every run also takes `--cache-dir` and `--h5`, which win over the configured
values. A **relative** `--h5` is resolved inside `data_dir`, so
`--h5 pineapple_960x544.h5` works from any directory; an absolute path is used
as given.

```bash
# per-run override
python experiments/run_ours.py --config configs/pineapple/ours.yaml \
    --cache-dir /scratch/$USER/odfund-cache

# or for a whole session
export ODFUND_CACHE_DIR=/scratch/$USER/odfund-cache
```

Weights are never stored in this repository. DINOv2 is downloaded on first use
into the HF cache; AM-RADIO's checkpoint and both baselines' checkpoints are
fetched by you and pointed at through `paths.local.yaml`.

---

## Running a single condition

Any key in a config is also a command-line flag, and the flag wins, so a
variation needs no new file:

```bash
python experiments/run_ours.py --config configs/pineapple/ours.yaml \
    --prototype cosine --otsu-classes 2 --out reports/ablation_cosine_c2.json
```

The three flags the paper ablates:

| flag             | paper default | what it turns off                                  |
|------------------|---------------|----------------------------------------------------|
| `--prototype`    | `whitened`    | `cosine` uses the plain mean-difference direction   |
| `--shrinkage`    | `auto`        | ratio rule `α = D/(D+n)`; accepts a float, or `ledoit-wolf` |
| `--otsu-classes` | `auto`        | fits the class count on support; `2` forces classic Otsu |

---

## Notes for reviewers

* **Nothing is trained.** There is no optimiser anywhere in `odfund/`. The only
  fitted quantities are the prototype, the Otsu class count and the acceptance
  thresholds, all estimated from the support boxes of the episode being
  evaluated.
* **Episodes are paired.** For a given seed, every method — ours and both
  baselines — sees the identical support images, because the draw depends only
  on the capture-block table and the seed. Method differences are therefore
  measured within seed. See the module docstring of `odfund/episodes.py`.
* **Blocks, not frames.** Episodes draw whole capture blocks, so near-duplicate
  frames of one physical scene cannot straddle the support/query boundary.
* **Test split.** Pineapple results are on the held-out test split; `val` was
  used during development only.

## Citation

```bibtex
@inproceedings{gonzalez2026support,
  title     = {Support-Conditioned Otsu Few-Shot Detection},
  author    = {Gonzalez Hernandez, Manfred},
  booktitle = {WACV},
  year      = {2026}
}
```
