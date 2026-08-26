"""Prepare and run the paired PET-DINO/GeCo2 few-shot benchmark.

The two upstream projects require separate environments.  This orchestrator
runs episode preparation in the current OD-Fund-D environment, then dispatches
each adapter to the Python executable recorded in one YAML file.  Prediction
JSONL files are appended one query at a time, so repeating the command resumes
instead of discarding completed inference.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
from odfund.baselines.common import (
    load_yaml, prepare_manifest, write_json_atomic,
)


def _absolute(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _run(command: list[str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _method_command(name: str, cfg: dict, args: argparse.Namespace) -> list[str]:
    common = [
        "--manifest", str(_absolute(cfg["manifest"])),
        "--iou-threshold", str(cfg.get("iou_threshold", 0.5)),
    ]
    section = cfg[name]
    python = _absolute(section["python"])
    if not python.exists():
        raise FileNotFoundError(
            f"{name} Python does not exist: {python}. Run the setup commands "
            "in docs/fewshot_sota_baselines.md first.")
    if name == "pet_dino":
        root = _absolute(section["root"])
        command = [
            str(python), str(REPO_ROOT / "scripts/fewshot_pet_dino.py"),
            *common,
            "--pet-root", str(root),
            "--config", str(_absolute(section["config"])),
            "--checkpoint", str(_absolute(section["checkpoint"])),
            "--bert", str(_absolute(section["bert"])),
            "--work-dir", str(_absolute(section["work_dir"])),
            "--out", str(_absolute(section["out"])),
            "--device", str(section.get("device", "cuda:0")),
            "--score-threshold", str(section.get("score_threshold", 0.3)),
            "--repository-commit", _commit(root),
        ]
    elif name == "geco2":
        root = _absolute(section["root"])
        command = [
            str(python), str(REPO_ROOT / "scripts/fewshot_geco2.py"),
            *common,
            "--geco-root", str(root),
            "--checkpoint", str(_absolute(section["checkpoint"])),
            "--work-dir", str(_absolute(section["work_dir"])),
            "--out", str(_absolute(section["out"])),
            "--device", str(section.get("device", "cuda:0")),
            "--relative-threshold", str(section.get("relative_threshold", 0.33)),
            "--nms-iou", str(section.get("nms_iou", 0.5)),
            "--repository-commit", _commit(root),
        ]
    else:
        raise ValueError(name)
    if args.max_episodes is not None:
        command += ["--max-episodes", str(args.max_episodes)]
    if args.max_queries is not None:
        command += ["--max-queries", str(args.max_queries)]
    return command


def _combine(cfg: dict, methods: list[str]) -> None:
    documents = {}
    for method in methods:
        output = _absolute(cfg[method]["out"])
        if output.exists():
            documents[method] = json.loads(output.read_text())
    combined = {
        "protocol": (f"paired cross-image {cfg.get('modality', 'rgb')} "
                     "few-shot detection"),
        "dataset": cfg.get("dataset", "pineapple"),
        "modality": cfg.get("modality", "rgb"),
        "class_name": cfg.get("class_name", "pineapple"),
        "manifest": str(_absolute(cfg["manifest"])),
        "shots": cfg["shots"], "seeds": cfg["seeds"],
        "query_split": cfg.get("query_split", "val"),
        "no_target_finetuning": True,
        "no_query_annotation_tuning": True,
        "methods": documents,
    }
    write_json_atomic(_absolute(cfg["out"]), combined)
    print(f"\nwrote {_absolute(cfg['out'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=("pet_dino", "geco2"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--max-episodes", type=int,
                        help="debug only: process at most this many episodes")
    parser.add_argument("--max-queries", type=int,
                        help="debug only: process this many unfinished queries per episode")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    methods = args.methods or list(cfg.get("methods", ["pet_dino", "geco2"]))

    if not args.skip_prepare:
        manifest = prepare_manifest(
            _absolute(cfg["h5"]), _absolute(cfg["export_dir"]),
            _absolute(cfg["manifest"]), [int(x) for x in cfg["shots"]],
            int(cfg["seeds"]), cfg.get("query_split", "val"),
            int(cfg.get("image_size", 544)),
            cfg.get("modality", "rgb"), cfg.get("class_name", "pineapple"))
        print(f"prepared {len(manifest['episodes'])} paired episodes, "
              f"{len(manifest['queries'])} queries each")
    if args.prepare_only:
        return

    for method in methods:
        _run(_method_command(method, cfg, args))
    _combine(cfg, methods)


if __name__ == "__main__":
    main()
