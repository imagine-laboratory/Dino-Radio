# External baselines: PET-DINO and GeCo2

Both baselines are separate published systems with their own dependency stacks,
which conflict with each other and with this repository. Rather than vendor or
reconcile them, each is driven **in its own interpreter** through a subprocess:
`odfund/baselines/` writes an episode to disk, invokes the foreign interpreter,
and reads its predictions back.

That is also what keeps the comparison honest. Every method -- ours and both
baselines -- is handed the *identical* support images for a given seed, because
the episode draw depends only on the capture-block table and the seed, never on
a model (see `odfund/episodes.py`).

## Setup

Create one environment per baseline, following each project's own instructions:

```bash
git clone https://github.com/fuweifuvtoo/PET_DINO.git  /path/to/PET_DINO
git clone https://github.com/jerpelhan/GECO2.git       /path/to/GECO2
conda create -n pet-dino python=3.9 && ...   # per that repo's README
conda create -n geco2    python=3.10 && ...  # per that repo's README
```

Download each project's released checkpoint, then record the locations once:

```yaml
# paths.local.yaml
pet_dino_python: /path/to/envs/pet-dino/bin/python
pet_dino_root: /path/to/PET_DINO
pet_dino_config: /path/to/PET_DINO/configs/pet_dino/pet_dino_swin-t_8xb4_12e_obj365.py
pet_dino_checkpoint: /path/to/PET_DINO/pretrained/pet_dino_swin-t_8xb4_12e_obj365.pth
pet_dino_bert: /path/to/PET_DINO/pretrained/bert-base-uncased

geco2_python: /path/to/envs/geco2/bin/python
geco2_root: /path/to/GECO2
geco2_checkpoint: /path/to/GECO2/CNTQG_multitrain_ca44.pth
```

The configs in `configs/*/baselines_*.yaml` refer to these as `${pet_dino_python}`
and so on, so they stay machine-independent. A missing key fails immediately
with a message naming the key, rather than part-way through a sweep.

## Running

```bash
python experiments/run_baselines.py --config configs/pineapple/baselines_rgb.yaml
```

Predictions are cached per query image, so an interrupted run resumes.

## Depth

Neither baseline takes a depth channel. For the depth condition they are given
depth replicated to three channels and passed through their normal RGB path --
the strongest honest option, and the reason the paper reports them as RGB-only
in the RGB+D comparison.
