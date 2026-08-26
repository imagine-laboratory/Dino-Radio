"""Path resolution: environment beats paths.local.yaml beats the default."""

from __future__ import annotations

import pytest

from odfund import paths


def test_env_overrides_default(monkeypatch):
    monkeypatch.setenv("ODFUND_DATA_DIR", "/tmp/somewhere")
    paths._cache = None
    assert paths.get("data_dir") == "/tmp/somewhere"


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        paths.get("not_a_real_key")


def test_require_names_both_ways_to_set_it(monkeypatch):
    """An unset external checkout must fail with an actionable message."""
    monkeypatch.delenv("RADIO_ROOT", raising=False)
    paths._cache = {}
    with pytest.raises(SystemExit) as excinfo:
        paths.require("radio_root")
    message = str(excinfo.value)
    assert "RADIO_ROOT" in message and "paths.local.yaml" in message


def test_describe_lists_every_key():
    described = paths.describe()
    for key in ("data_dir", "radio_root", "geco2_python"):
        assert key in described
