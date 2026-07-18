from __future__ import annotations

import pytest
from pydantic import ValidationError

from k3_inference.config import load_config


def test_all_shipping_configs_validate() -> None:
    for path in (
        "configs/dev.yaml",
        "configs/k3-nvl72.yaml",
        "configs/k3-nvl72-72rank.yaml",
        "configs/k3-nvl72-fp8-kv.yaml",
        "configs/k3-nvl72-nvfp4.yaml",
    ):
        assert load_config(path).hardware.count > 0


def test_world_size_is_checked(tmp_path) -> None:
    source = open("configs/dev.yaml", encoding="utf-8").read()
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        source.replace("expected_world_size: 1", "expected_world_size: 2"), encoding="utf-8"
    )
    with pytest.raises(ValidationError):
        load_config(bad)
