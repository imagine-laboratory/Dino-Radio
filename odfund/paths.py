"""Every machine-specific path in one place.

Nothing under :mod:`odfund` hardcodes a location.  A path is resolved in three
steps, first match wins:

1. an environment variable (``ODFUND_DATA_DIR``, ``RADIO_ROOT``, ...);
2. the corresponding key in ``paths.local.yaml`` at the repository root;
3. the built-in default, which is relative to the repository.

That ordering means a new machine needs only ``cp paths.example.yaml
paths.local.yaml`` and an edit, while CI or a batch script can override any
single entry without touching a file.  ``paths.local.yaml`` is git-ignored, so
one checkout can serve several machines.

Nothing here touches the filesystem on import; call :func:`require` when a path
must exist, so a missing external checkout fails with a message that names both
the key and the two ways to set it.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_FILE = REPO_ROOT / "paths.local.yaml"

_DEFAULTS: dict[str, str] = {
    # Datasets and derived artefacts.
    "data_dir": str(REPO_ROOT / "data"),
    "cache_dir": str(REPO_ROOT / "cache"),
    "runs_dir": str(REPO_ROOT / "runs"),
    "reports_dir": str(REPO_ROOT / "reports"),
    # AM-RADIO: a source checkout (for hubconf) plus a checkpoint.
    "radio_root": "",
    "radio_checkpoint": "",
    # External baselines. Each runs in its own interpreter; see docs/baselines.md.
    "pet_dino_python": "",
    "pet_dino_root": "",
    "pet_dino_config": "",
    "pet_dino_checkpoint": "",
    "pet_dino_bert": "",
    "geco2_python": "",
    "geco2_root": "",
    "geco2_checkpoint": "",
    # Depth Anything 3, used to predict depth for datasets without a usable
    # sensor channel.
    "da3_python": "",
    "da3_model": "depth-anything/DA3MONO-LARGE",
}

# Environment variable per key. The three well-known ones keep their
# conventional names so an existing shell profile keeps working.
_ENV = {key: {"radio_root": "RADIO_ROOT",
              "radio_checkpoint": "RADIO_CHECKPOINT",
              "pet_dino_root": "PET_DINO_ROOT",
              "geco2_root": "GECO2_ROOT"}.get(key, f"ODFUND_{key.upper()}")
        for key in _DEFAULTS}

_cache: dict[str, str] | None = None


def _local() -> dict[str, str]:
    """Read ``paths.local.yaml`` once, tolerating its absence."""
    global _cache
    if _cache is None:
        _cache = {}
        if _LOCAL_FILE.exists():
            import yaml
            loaded = yaml.safe_load(_LOCAL_FILE.read_text()) or {}
            _cache = {str(k): str(v) for k, v in loaded.items() if v is not None}
    return _cache


def get(key: str) -> str:
    """Resolve one key. Returns the empty string when it is unset everywhere."""
    if key not in _DEFAULTS:
        raise KeyError(f"unknown path key {key!r}; known keys: "
                       f"{', '.join(sorted(_DEFAULTS))}")
    return os.environ.get(_ENV[key]) or _local().get(key) or _DEFAULTS[key]


def path(key: str) -> Path:
    """Resolve one key as a :class:`Path` (possibly nonexistent)."""
    return Path(get(key)).expanduser()


def require(key: str) -> Path:
    """Resolve a key that the caller cannot proceed without.

    Raising here, with the environment variable and the file key both named,
    turns "no such file" thirty seconds into a run into one actionable line.
    """
    value = get(key)
    if not value:
        raise SystemExit(
            f"path {key!r} is not configured.\n"
            f"  set the environment variable {_ENV[key]}, or add\n"
            f"    {key}: /path/to/it\n"
            f"  to {_LOCAL_FILE}  (copy paths.example.yaml to start)")
    resolved = Path(value).expanduser()
    if not resolved.exists():
        raise SystemExit(f"path {key!r} points at {resolved}, which does not exist")
    return resolved


def describe() -> str:
    """Every key, its value, and where that value came from."""
    rows = []
    for key in sorted(_DEFAULTS):
        if os.environ.get(_ENV[key]):
            source = f"env {_ENV[key]}"
        elif _local().get(key):
            source = "paths.local.yaml"
        elif _DEFAULTS[key]:
            source = "default"
        else:
            source = "UNSET"
        rows.append(f"  {key:20s} {get(key) or '-':60s} {source}")
    return "\n".join(rows)


def main() -> None:
    """Print every key, its resolved value, and where that value came from."""
    print(f"repository root: {REPO_ROOT}\n")
    print(describe())


if __name__ == "__main__":
    main()
