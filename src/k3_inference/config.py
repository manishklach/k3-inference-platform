from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelSettings(BaseModel):
    id: str
    path: str
    served_name: str = "kimi-k3"
    max_model_len: int = Field(default=131_072, gt=0)
    trust_remote_code: bool = False
    quantization: str | None = None


class ParallelismSettings(BaseModel):
    tensor_parallel: int = Field(default=1, gt=0)
    data_parallel: int = Field(default=1, gt=0)
    pipeline_parallel: int = Field(default=1, gt=0)
    expert_parallel: bool = True
    expert_load_balancing: bool = True
    expected_world_size: int | None = None

    @property
    def world_size(self) -> int:
        return self.tensor_parallel * self.data_parallel * self.pipeline_parallel

    @model_validator(mode="after")
    def check_world_size(self) -> "ParallelismSettings":
        if self.expected_world_size and self.world_size != self.expected_world_size:
            raise ValueError(
                f"parallelism product is {self.world_size}, expected {self.expected_world_size}"
            )
        return self


class HardwareSettings(BaseModel):
    accelerator: str
    count: int = Field(gt=0)
    memory_gb: float = Field(gt=0)
    hbm_bandwidth_tbps: float = Field(gt=0)
    interconnect: str
    reserved_memory_fraction: float = Field(default=0.12, ge=0, lt=1)


class TierSettings(BaseModel):
    name: str
    max_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    max_concurrency: int = Field(gt=0)
    queue_timeout_seconds: float = Field(default=30, gt=0)


class GatewaySettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    upstream_url: str = "http://127.0.0.1:8001"
    upstream_api_key: str | None = None
    request_timeout_seconds: float = 600
    tiers: list[TierSettings]

    @model_validator(mode="after")
    def unique_tiers(self) -> "GatewaySettings":
        names = [tier.name for tier in self.tiers]
        if len(names) != len(set(names)):
            raise ValueError("gateway tier names must be unique")
        return self


class EngineSettings(BaseModel):
    gpu_memory_utilization: float = Field(default=0.88, gt=0, le=1)
    max_num_batched_tokens: int = Field(default=8192, gt=0)
    max_num_seqs: int = Field(default=256, gt=0)
    prefix_caching: bool = True
    extra_args: list[str] = Field(default_factory=list)


class PlatformConfig(BaseModel):
    model: ModelSettings
    parallelism: ParallelismSettings
    hardware: HardwareSettings
    engine: EngineSettings
    gateway: GatewaySettings
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def hardware_covers_world(self) -> "PlatformConfig":
        if self.hardware.count < self.parallelism.world_size:
            raise ValueError(
                f"hardware has {self.hardware.count} accelerators but world size is "
                f"{self.parallelism.world_size}"
            )
        return self


def load_config(path: str | Path) -> PlatformConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return PlatformConfig.model_validate(raw)
