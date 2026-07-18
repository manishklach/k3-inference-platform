from __future__ import annotations

import json
import struct
from pathlib import Path

from k3_inference.checkpoint import inspect_local_checkpoint, validate_inventory


def write_safetensors(path: Path) -> None:
    header = {
        "weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
        "__metadata__": {"format": "pt"},
    }
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(64))


def test_local_inventory_and_release_gate(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(
        json.dumps({"num_experts": 8, "num_experts_per_tok": 2}), encoding="utf-8"
    )
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("test", encoding="utf-8")

    inventory = inspect_local_checkpoint(tmp_path)
    assert inventory.parameter_count == 32
    assert inventory.storage_bytes == 64
    assert inventory.dtypes == {"BF16": 32}
    assert validate_inventory(
        inventory,
        {
            "minimum_parameters": 32,
            "maximum_parameters": 32,
            "required_config": {"num_experts": 8, "num_experts_per_tok": 2},
        },
    ) == []


def test_gate_reports_mismatch(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "model.safetensors")
    inventory = inspect_local_checkpoint(tmp_path)
    errors = validate_inventory(inventory, {"minimum_parameters": 100})
    assert any("parameter count" in error for error in errors)
    assert "tokenizer files are missing" in errors
