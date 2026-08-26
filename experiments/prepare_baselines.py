"""Export the shared paired episodes used by PET-DINO and GeCo2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from odfund.baselines.common import load_yaml, prepare_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    manifest = prepare_manifest(
        Path(cfg["h5"]), Path(cfg["export_dir"]), Path(cfg["manifest"]),
        [int(x) for x in cfg["shots"]], int(cfg["seeds"]),
        cfg.get("query_split", "val"), int(cfg.get("image_size", 544)))
    print(f"wrote {cfg['manifest']}")
    print(f"{len(manifest['episodes'])} episodes, "
          f"{len(manifest['support'])} unique support images, "
          f"{len(manifest['queries'])} query images")


if __name__ == "__main__":
    main()
