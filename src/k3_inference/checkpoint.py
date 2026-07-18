from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from .models import CheckpointInventory, TensorRecord

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class CheckpointError(RuntimeError):
    pass


def _product(shape: list[int]) -> int:
    return math.prod(shape) if shape else 1


def _parse_safetensors_header(path: Path) -> list[TensorRecord]:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise CheckpointError(f"{path} is too short to be a Safetensors file")
        header_length = struct.unpack("<Q", prefix)[0]
        if header_length <= 0 or header_length > 512 * 1024 * 1024:
            raise CheckpointError(f"{path} has an invalid header length: {header_length}")
        header = json.loads(handle.read(header_length))

    records: list[TensorRecord] = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = str(info["dtype"])
        shape = tuple(int(v) for v in info["shape"])
        offsets = info.get("data_offsets", [0, 0])
        storage_bytes = int(offsets[1]) - int(offsets[0])
        parameters = _product(list(shape))
        if storage_bytes < 0:
            raise CheckpointError(f"negative data range for tensor {name} in {path}")
        records.append(
            TensorRecord(
                name=name,
                dtype=dtype,
                shape=shape,
                file=path.name,
                parameters=parameters,
                storage_bytes=storage_bytes,
            )
        )
    return records


def inspect_local_checkpoint(source: str | Path) -> CheckpointInventory:
    root = Path(source).expanduser().resolve()
    if not root.exists():
        raise CheckpointError(f"checkpoint path does not exist: {root}")
    if root.is_file():
        files = [root]
        base = root.parent
    else:
        files = sorted(root.glob("*.safetensors"))
        base = root
    if not files:
        raise CheckpointError(f"no .safetensors files found in {root}")

    inventory = CheckpointInventory(source=str(root))
    for file in files:
        inventory.tensors.extend(_parse_safetensors_header(file))
        inventory.files.append(file.name)

    config_path = base / "config.json"
    if config_path.exists():
        inventory.config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        inventory.warnings.append("config.json is missing")

    inventory.tokenizer_present = any(
        (base / name).exists()
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    )
    inventory.chat_template_present = (base / "chat_template.jinja").exists() or bool(
        inventory.config.get("chat_template")
    )
    inventory.license_present = any(
        (base / name).exists() for name in ("LICENSE", "LICENSE.md", "LICENSE.txt")
    )
    return inventory


def inspect_remote_checkpoint(repo_id: str, revision: str | None = None) -> CheckpointInventory:
    try:
        from huggingface_hub import HfApi, get_safetensors_metadata
    except ImportError as exc:  # pragma: no cover
        raise CheckpointError("huggingface-hub is required for remote inspection") from exc

    metadata = get_safetensors_metadata(repo_id, revision=revision)
    api = HfApi()
    repo_files = api.list_repo_files(repo_id, revision=revision)
    inventory = CheckpointInventory(source=f"hf://{repo_id}@{revision or 'main'}")
    for filename, file_metadata in metadata.files_metadata.items():
        inventory.files.append(filename)
        for name, info in file_metadata.tensors.items():
            shape = tuple(int(value) for value in info.shape)
            parameters = _product(list(shape))
            dtype = str(info.dtype)
            item_size = DTYPE_BYTES.get(dtype.upper(), 0)
            inventory.tensors.append(
                TensorRecord(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    file=filename,
                    parameters=parameters,
                    storage_bytes=parameters * item_size,
                )
            )
    inventory.tokenizer_present = any("tokenizer" in name for name in repo_files)
    inventory.chat_template_present = "chat_template.jinja" in repo_files
    inventory.license_present = any(
        Path(name).name.upper().startswith("LICENSE") for name in repo_files
    )
    return inventory


def inspect_checkpoint(source: str, revision: str | None = None) -> CheckpointInventory:
    path = Path(source).expanduser()
    if path.exists():
        return inspect_local_checkpoint(path)
    return inspect_remote_checkpoint(source, revision=revision)


def validate_inventory(inventory: CheckpointInventory, profile: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    minimum = int(profile.get("minimum_parameters", 0))
    maximum = int(profile.get("maximum_parameters", 2**63 - 1))
    if not minimum <= inventory.parameter_count <= maximum:
        errors.append(
            f"parameter count {inventory.parameter_count:,} is outside "
            f"[{minimum:,}, {maximum:,}]"
        )
    required_config = profile.get("required_config", {})
    for key, expected in required_config.items():
        actual = inventory.config.get(key)
        if isinstance(expected, list):
            if actual not in expected:
                errors.append(f"config.{key}={actual!r}; expected one of {expected!r}")
        elif actual != expected:
            errors.append(f"config.{key}={actual!r}; expected {expected!r}")
    if profile.get("require_tokenizer", True) and not inventory.tokenizer_present:
        errors.append("tokenizer files are missing")
    if profile.get("require_chat_template", True) and not inventory.chat_template_present:
        errors.append("chat template is missing")
    if profile.get("require_license", True) and not inventory.license_present:
        errors.append("license file is missing")
    return errors
