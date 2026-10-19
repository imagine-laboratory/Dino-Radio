"""The paired episode protocol and the statistics reported over it.

Pairing is why a comparison here is worth more than two independent runs.  The
support set for seed *k* depends only on the capture-block table and the seed::

    rng    = np.random.default_rng(seed)
    blocks = rng.permutation(np.unique(tr_block))[:n_shot]
    pick   = [rng.choice(rows_in(b)) for b in blocks]

None of that touches an encoder, so seed *k* hands every method -- ours and both
baselines -- the *identical* support images.  Method differences are therefore
measured within seed, and the seed-to-seed variance (which is large, because
which frames you happen to draw matters more than which backbone reads them)
cancels out of the difference.  Drawing whole capture blocks rather than
individual frames is what keeps near-duplicate frames from straddling the
support/query boundary.

Reported per (encoder, mode, shot): mean, sd and a 95% t-interval over seeds.
Reported per (mode, shot) for a pair: the mean paired difference, its 95% CI, a
two-sided Wilcoxon signed-rank test -- F1 over five seeds does not earn a
normality assumption -- and the win/loss/tie counts.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from odfund import paths

from odfund.encoders.backbones import (
    MODEL_ID, RADIO_ROOT, RADIO_VERSION, build_feature_cache,
)


# name -> (cache path, label, resolution, encoder kind, adaptor, default cache batch)
ENCODERS = {
    "dinov2": ("fewshot_448.pt", "DINOv2-B", 448,
                "dinov2", None, 16),
    "radio": ("fewshot_512_radio.pt", "AM-RADIO", 512,
              "radio", None, 16),
    "radio1024": ("fewshot_1024_radio.pt", "AM-RADIO 1024px", 1024,
                  "radio", None, 8),
    "radiosam": ("fewshot_512_radio_sam.pt", "AM-RADIO + SAM", 512,
                 "radio", "sam", 16),
    # RADIO's other distilled readout heads: the same trunk tokens projected
    # into one teacher's convention, all on the same 32x32 grid at 512px.
    "radioclip": ("fewshot_512_radio_clip.pt", "AM-RADIO + CLIP",
                  512, "radio", "clip", 16),
    "radiosiglip": ("fewshot_512_radio_siglip.pt",
                    "AM-RADIO + SigLIP", 512, "radio", "siglip", 16),
    "radiodino": ("fewshot_512_radio_dinov2.pt",
                  "AM-RADIO + DINOv2", 512, "radio", "dino_v2", 16),
    # Not a foundation model: the ablation's control for how much of the
    # result the frozen VFM itself carries.
    "resnet50": ("fewshot_512_resnet50.pt", "ResNet-50 (IN-1k)", 512,
                 "resnet50", None, 16),
}


SHOT_UNITS = ("images", "instances")


def draw_episode(blocks: np.ndarray, box_counts, shot: int, seed: int,
                 unit: str = "images") -> list[tuple[int, np.ndarray]]:
    """-> [(train position, indices of its boxes that are annotated), ...].

    ``unit="images"`` is the published protocol: ``shot`` images, one from
    each of ``shot`` seeded capture blocks, every box annotated.

    ``unit="instances"`` makes ``shot`` the number of annotated objects.
    Images are drawn in the identical seeded order -- so a seed's first m
    images are the same under either unit -- and taken whole until the next
    one would overshoot; that image contributes a seeded random subset of its
    boxes and its other objects stay unlabelled, as in the standard K-instance
    few-shot protocol.  Images without a box are skipped.
    """
    if unit not in SHOT_UNITS:
        raise ValueError(f"unit must be one of {SHOT_UNITS}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.unique(blocks))
    if unit == "images":
        return [(int(position), np.arange(int(box_counts[position])))
                for position in (rng.choice(np.nonzero(blocks == block)[0])
                                 for block in order[:shot])]
    picks, total = [], 0
    for block in order:
        position = int(rng.choice(np.nonzero(blocks == block)[0]))
        count = int(box_counts[position])
        if count == 0:
            continue
        take = min(count, shot - total)
        kept = (np.arange(count) if take == count
                else np.sort(rng.choice(count, size=take, replace=False)))
        picks.append((position, kept))
        total += take
        if total == shot:
            return picks
    raise ValueError(f"{shot} instances requested but the train split holds "
                     f"only {total} across its capture blocks")


def ensure_feature_cache(name: str, args: argparse.Namespace) -> Path:
    """Build a requested encoder cache through the toolbox when it is missing."""
    cache_name, label, res, encoder, adaptor, default_batch = ENCODERS[name]
    # Caches are large and regenerable, so they usually live on scratch rather
    # than beside the code. --cache-dir wins; otherwise paths.cache_dir decides.
    # The file names are fixed either way, so pointing a run at an existing
    # directory reuses that cache instead of rebuilding it.
    cache = paths.cache_file(cache_name, getattr(args, "cache_dir", None))
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return cache

    batch = args.cache_batch if args.cache_batch is not None else default_batch
    print(f"\n{name}  ({label}) cache missing: {cache}")
    print(f"building it with {encoder} at {res}px (batch {batch})", flush=True)
    build_feature_cache(
        args.h5, cache,
        encoder=encoder,
        encoder_id=args.encoder_id,
        radio_root=args.radio_root,
        radio_version=args.radio_version,
        radio_adaptor=adaptor,
        res=res,
        batch=batch,
        query_split=getattr(args, "query_split", "val"),
    )
    if not cache.exists():
        raise RuntimeError(f"feature-cache builder returned without creating {cache}")
    return cache


def t_crit(df: int, conf: float = 0.95) -> float:
    """Two-sided t critical value; falls back to a table if scipy is absent."""
    try:
        from scipy import stats
        return float(stats.t.ppf(0.5 + conf / 2, df))
    except ImportError:
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
                 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
                 19: 2.093, 24: 2.064, 29: 2.045, 39: 2.023, 59: 2.001}
        for k in sorted(table):
            if df <= k:
                return table[k]
        return 1.96


def ci95(v: np.ndarray) -> tuple[float, float, float]:
    """-> (mean, half-width, sd). Half-width is 0 for a single sample."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    m, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    half = t_crit(n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return m, float(half), sd


def wilcoxon_p(d: np.ndarray) -> float | None:
    """Two-sided Wilcoxon signed-rank on paired differences; None if degenerate."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) < 6:          # below this the test has no resolution at alpha=.05
        return None
    try:
        from scipy import stats
        return float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    except ImportError:
        return None


def summarise(per_seed: dict, shots, metrics) -> dict:
    agg = {m: {} for m in per_seed}
    for m in per_seed:
        for s in shots:
            rs = per_seed[m][str(s)]
            if not rs:
                continue
            cell = {"n_seeds": len(rs)}
            for k in metrics:
                mean, half, sd = ci95(np.array([x[k] for x in rs]))
                cell[k] = mean
                cell[f"{k}_sd"] = sd
                cell[f"{k}_ci95"] = half
            agg[m][str(s)] = cell
    return agg


def paired(a: dict, bb: dict, shots, metrics) -> dict:
    """Per-seed differences a - b, matched on seed."""
    out = {m: {} for m in a}
    for m in a:
        for s in shots:
            ra, rb = a[m][str(s)], bb[m][str(s)]
            by_a = {x["seed"]: x for x in ra}
            by_b = {x["seed"]: x for x in rb}
            common = sorted(set(by_a) & set(by_b))
            if not common:
                continue
            cell = {"n_seeds": len(common)}
            for k in metrics:
                # Raw difference. For count_mae lower is better, so a positive
                # value favours `b` there; the report flips the sign when it
                # renders that row rather than storing a pre-flipped number.
                d = np.array([by_a[s_][k] - by_b[s_][k] for s_ in common])
                mean, half, sd = ci95(d)
                cell[f"d_{k}"] = mean
                cell[f"d_{k}_ci95"] = half
                cell[f"d_{k}_sd"] = sd
                cell[f"d_{k}_p"] = wilcoxon_p(d)
                cell[f"d_{k}_wins"] = int((d > 0).sum())
                cell[f"d_{k}_losses"] = int((d < 0).sum())
            out[m][str(s)] = cell
    return out


_PATH_KEYS = re.compile(r"\$\{([a-z0-9_]+)\}")


def _expand_paths(value: str, config: Path, ap: argparse.ArgumentParser) -> str:
    """Substitute ``${key}`` with the matching :mod:`odfund.paths` entry.

    Configs name datasets, caches and external checkouts, none of which sit in
    the same place on two machines.  Keeping them as ``${data_dir}`` means a new
    machine edits one file, ``paths.local.yaml``, instead of every config.
    """
    for key in _PATH_KEYS.findall(value):
        resolved = paths.get(key)
        if not resolved:
            ap.error(f"{config} refers to ${{{key}}}, which is not configured; "
                     f"add it to {paths.REPO_ROOT / 'paths.local.yaml'} "
                     f"(copy paths.example.yaml) or export its environment variable")
        value = value.replace("${" + key + "}", resolved)
    return value


def _config_argv(ap: argparse.ArgumentParser, config: Path) -> list[str]:
    """Convert a YAML mapping to CLI tokens so argparse validates every value."""
    try:
        raw = yaml.safe_load(config.read_text())
    except OSError as exc:
        ap.error(f"cannot read config {config}: {exc}")
    except yaml.YAMLError as exc:
        ap.error(f"invalid YAML in {config}: {exc}")

    if raw is None:
        return []
    if not isinstance(raw, dict):
        ap.error(f"{config}: top-level YAML value must be a mapping")

    actions = {a.dest: a for a in ap._actions}
    tokens: list[str] = []
    for key, value in raw.items():
        if not isinstance(key, str):
            ap.error(f"{config}: config keys must be strings, got {key!r}")
        dest = key.replace("-", "_")
        if dest == "config":
            ap.error(f"{config}: 'config' cannot be set inside a config file")
        action = actions.get(dest)
        if action is None:
            ap.error(f"{config}: unknown config key {key!r}")
        if value is None:
            ap.error(f"{config}: config value for {key!r} cannot be null")

        option = next((x for x in action.option_strings if x.startswith("--")), None)
        if option is None:
            ap.error(f"{config}: no command-line option corresponds to {key!r}")
        values = value if isinstance(value, list) else [value]
        if not values:
            ap.error(f"{config}: config list for {key!r} cannot be empty")
        tokens.extend([option, *(_expand_paths(str(x), config, ap) for x in values)])
    return tokens
