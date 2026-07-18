from __future__ import annotations

from k3_inference.config import load_config
from k3_inference.planner import build_capacity_plan, render_vllm_command


def test_dev_capacity_plan() -> None:
    config = load_config("configs/dev.yaml")
    plan = build_capacity_plan(config)
    assert plan.world_size == 1
    assert plan.minimum_accelerators > 0
    assert plan.hbm_headroom_bytes > 0


def test_k3_command_enables_expert_parallelism() -> None:
    config = load_config("configs/k3-nvl72.yaml")
    command = render_vllm_command(config)
    assert "--enable-expert-parallel" in command
    assert "--enable-eplb" in command
    assert command[0:2] == ["vllm", "serve"]


def test_fp8_kv_profile_is_explicit() -> None:
    config = load_config("configs/k3-nvl72-fp8-kv.yaml")
    command = render_vllm_command(config)
    assert "--kv-cache-dtype" in command
    assert command[command.index("--kv-cache-dtype") + 1] == "fp8_e4m3"


def test_nvfp4_profile_requires_a_distinct_quantized_checkpoint() -> None:
    config = load_config("configs/k3-nvl72-nvfp4.yaml")
    assert config.model.quantization == "nvfp4"
    assert config.model.path.endswith("-nvfp4")
