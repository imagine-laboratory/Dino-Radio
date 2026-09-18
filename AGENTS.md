# Repository Guidelines

## Project Structure & Module Organization

- `odfund/` contains the installable Python package: data builders, encoders,
  detector geometry/prototypes/decoding, baselines, and path configuration.

- `tests/` contains fast regression tests and committed golden results. Keep
  numerical fixtures stable unless a behavior change is intentional.

- `analysis/` regenerates paper figures and tables; `experiments/` contains
  dataset runners and shell entry points such as `experiments/pineapple.sh`.

- `configs/` stores per-dataset YAML configurations, `docs/` stores dataset,
  backbone, and baseline notes, `assets/` stores README/paper figures, and
  `reports/` stores tracked result tables. Local data, caches, and
  `paths.local.yaml` must remain uncommitted.

## Build, Test, and Development Commands

Use the supported Conda environment from the repository root:

```bash
conda env create -f environment.yml
cp paths.example.yaml paths.local.yaml  # edit local paths as needed