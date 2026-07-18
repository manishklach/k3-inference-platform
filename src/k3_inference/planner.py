from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .config import PlatformConfig
from .models import CheckpointInventory


@dataclass(frozen=True)
class CapacityPlan:
    weight_bytes: int
    effective_weight_bytes: int
    usable_hbm_bytes: int
    minimum_accelerators: int
    configured_accelerators: int
    world_size: int
    bytes_per_rank: float
    hbm_headroom_bytes: int
    ideal_weight_stream_tokens_per_second: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_capacity_plan(
    config: PlatformConfig,
    inventory: CheckpointInventory | None = None,
) -> CapacityPlan:
    assumptions = config.metadata.get("assumptions", {})
    weight_bytes = (
        inventory.storage_bytes
        if inventory and inventory.storage_bytes
        else int(assumptions.get("weight_bytes", 0))
    )
    if weight_bytes <= 0:
        parameters = int(assumptions.get("parameters", 0))
        bits = float(assumptions.get("bits_per_weight", 0))
        weight_bytes = int(parameters * bits / 8)
    overhead_fraction = float(assumptions.get("checkpoint_overhead_fraction", 0.08))
    effective_weight_bytes = int(weight_bytes * (1 + overhead_fraction))

    usable_per_gpu = int(
        config.hardware.memory_gb
        * 1_000_000_000
        * (1 - config.hardware.reserved_memory_fraction)
    )
    usable_hbm = usable_per_gpu * config.hardware.count
    minimum = math.ceil(effective_weight_bytes / usable_per_gpu)
    headroom = usable_hbm - effective_weight_bytes
    warnings: list[str] = []
    if headroom < 0:
        warnings.append("weights exceed configured usable HBM")
    if config.hardware.count < 64 and assumptions.get("k3_profile"):
        warnings.append("K3 pre-release guidance recommends 64 or more accelerators")
    if config.parallelism.world_size not in (64, 72) and assumptions.get("k3_profile"):
        warnings.append("world size is outside the initial 64/72-rank K3 evaluation set")

    aggregate_bandwidth = config.hardware.hbm_bandwidth_tbps * config.parallelism.world_size
    ideal_tps = (
        aggregate_bandwidth * 1_000_000_000_000 / effective_weight_bytes
        if effective_weight_bytes
        else 0
    )
    return CapacityPlan(
        weight_bytes=weight_bytes,
        effective_weight_bytes=effective_weight_bytes,
        usable_hbm_bytes=usable_hbm,
        minimum_accelerators=minimum,
        configured_accelerators=config.hardware.count,
        world_size=config.parallelism.world_size,
        bytes_per_rank=effective_weight_bytes / config.parallelism.world_size,
        hbm_headroom_bytes=headroom,
        ideal_weight_stream_tokens_per_second=ideal_tps,
        warnings=tuple(warnings),
    )


def render_vllm_command(config: PlatformConfig) -> list[str]:
    command = [
        "vllm",
        "serve",
        config.model.path,
        "--served-model-name",
        config.model.served_name,
        "--tensor-parallel-size",
        str(config.parallelism.tensor_parallel),
        "--data-parallel-size",
        str(config.parallelism.data_parallel),
        "--pipeline-parallel-size",
        str(config.parallelism.pipeline_parallel),
        "--gpu-memory-utilization",
        str(config.engine.gpu_memory_utilization),
        "--max-model-len",
        str(config.model.max_model_len),
        "--max-num-batched-tokens",
        str(config.engine.max_num_batched_tokens),
        "--max-num-seqs",
        str(config.engine.max_num_seqs),
    ]
    if config.parallelism.expert_parallel:
        command.append("--enable-expert-parallel")
    if config.parallelism.expert_load_balancing:
        command.append("--enable-eplb")
    if config.engine.prefix_caching:
        command.append("--enable-prefix-caching")
    if config.model.trust_remote_code:
        command.append("--trust-remote-code")
    if config.model.quantization:
        command.extend(["--quantization", config.model.quantization])
    command.extend(config.engine.extra_args)
    return command

