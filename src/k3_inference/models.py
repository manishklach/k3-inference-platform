from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TensorRecord:
    name: str
    dtype: str
    shape: tuple[int, ...]
    file: str
    parameters: int
    storage_bytes: int


@dataclass
class CheckpointInventory:
    source: str
    tensors: list[TensorRecord] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    tokenizer_present: bool = False
    chat_template_present: bool = False
    license_present: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def parameter_count(self) -> int:
        return sum(t.parameters for t in self.tensors)

    @property
    def storage_bytes(self) -> int:
        return sum(t.storage_bytes for t in self.tensors)

    @property
    def dtypes(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for tensor in self.tensors:
            result[tensor.dtype] = result.get(tensor.dtype, 0) + tensor.parameters
        return dict(sorted(result.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "summary": {
                "parameter_count": self.parameter_count,
                "storage_bytes": self.storage_bytes,
                "tensor_count": len(self.tensors),
                "file_count": len(self.files),
                "dtypes": self.dtypes,
            },
            "config": self.config,
            "tokenizer_present": self.tokenizer_present,
            "chat_template_present": self.chat_template_present,
            "license_present": self.license_present,
            "warnings": self.warnings,
            "files": self.files,
            "tensors": [asdict(t) for t in self.tensors],
        }


@dataclass(frozen=True)
class Accelerator:
    name: str
    count: int
    memory_gb: float
    hbm_bandwidth_tbps: float
    interconnect: str

    @property
    def total_memory_gb(self) -> float:
        return self.count * self.memory_gb

    @property
    def total_hbm_bandwidth_tbps(self) -> float:
        return self.count * self.hbm_bandwidth_tbps

