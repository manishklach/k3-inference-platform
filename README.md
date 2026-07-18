# K3 Inference Platform

Production-oriented control plane, admission gateway, capacity planner, release-gate harness, and benchmark suite for serving Kimi K3 after its official checkpoint is available.

> **Release status:** the control plane is implemented and CI-tested. Production K3 promotion intentionally remains closed until the immutable checkpoint, model card, engine compatibility, and NVL72 measurements pass the release gates.

## Why this repository exists

Large sparse mixture-of-experts models fail in production for reasons that are easy to miss in a single launch command: weight storage and HBM headroom, expert placement, long-context KV-cache pressure, multimodal admission, queueing, tokenizer/template drift, and tail latency under routing imbalance.

This repository turns those concerns into reviewable artifacts and repeatable commands. It keeps facts discovered from the checkpoint separate from pre-release assumptions, so a downloaded directory cannot silently become a production deployment merely because the files finished downloading.

## What is included

| Area | Capability |
| --- | --- |
| Checkpoint forensics | Header-only Safetensors inventory, dtype/parameter/storage summaries, local or Hugging Face inspection |
| Release gates | Parameter count, expert topology, context length, tokenizer, chat template, and license checks |
| Capacity planning | Effective weight bytes, usable HBM, bytes/rank, minimum accelerators, headroom, and an explicitly labeled bandwidth ceiling |
| Launch engineering | Reviewable vLLM command rendering with TP/DP/EP/EPLB, prefix caching, context, and batching settings |
| Traffic control | OpenAI-compatible gateway with context tiers, concurrency semaphores, queue timeouts, multimodal reserves, streaming, and Prometheus metrics |
| Evidence | Correctness suite, context sweep, online TTFT/ITL/throughput benchmark, and expert-routing balance analysis |
| Operations | Docker Compose development stack, NVL72 Kubernetes manifests, release-day scripts, alerts, and runbooks |

## Architecture

```text
checkpoint -> inspect -> release gates -> capacity plan -> launch candidate
                                                        |
client -> gateway -> admission tier -> vLLM engine -> model response
             |             |              |
          metrics      queue limits    NCCL/NVLink
```

The production candidate uses TP8 × DP8 with expert parallelism and EPLB enabled. A K3 replica is scheduled as one tightly coupled 64-GPU NVLink domain; the Kubernetes manifest deliberately prevents a normal multi-node placement from looking like a valid benchmark.

See [docs/architecture.md](docs/architecture.md) for control-plane boundaries, [docs/hardware.md](docs/hardware.md) for NVL72 requirements, and [docs/quantization.md](docs/quantization.md) for the promotion gates.

## Quickstart

Requirements: Python 3.11+, a Linux or Windows development environment, and a reviewed Python package installation. GPU serving additionally requires a compatible NVIDIA driver, CUDA/NCCL stack, vLLM build, and model artifact.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest
k3ctl validate-config configs/dev.yaml
k3ctl plan configs/k3-nvl72.yaml
k3ctl render-command configs/k3-nvl72.yaml
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.

### Synthetic checkpoint validation

This exercises inventory and gate machinery without downloading K3 weights:

```bash
python scripts/make_synthetic_checkpoint.py artifacts/synthetic-k3
k3ctl inspect artifacts/synthetic-k3
k3ctl validate-checkpoint artifacts/synthetic-k3 \
  --profile configs/synthetic-release-gates.yaml
```

### Run the gateway locally

The gateway forwards to any OpenAI-compatible upstream:

```bash
export K3_GATEWAY_CONFIG=configs/dev.yaml
export K3_UPSTREAM_URL=http://127.0.0.1:8001
k3-gateway
```

Endpoints include `/healthz`, `/readyz`, `/metrics`, and `/v1/chat/completions`. The tokenizer-free estimate is an admission safety bound only; it is not used for billing or correctness.

## Release-day workflow

Use an immutable checkpoint revision or local artifact digest:

```bash
export K3_MODEL_DIR=/models/Kimi-K3
./scripts/release_gate.sh
```

PowerShell:

```powershell
./scripts/release_gate.ps1 -ModelDir C:\models\Kimi-K3
```

The workflow creates an inventory, applies `configs/k3-release-gates.yaml`, and writes a capacity plan. Only after those gates pass should the NVL72 candidate be launched. The full checklist is in [docs/release-day.md](docs/release-day.md).

## Benchmarking

The benchmark suite measures evidence rather than theoretical peak claims:

```bash
python benchmark/correctness.py dataset.jsonl \
  --url http://127.0.0.1:8080/v1/chat/completions

python benchmark/context_sweep.py \
  --url http://127.0.0.1:8080/v1/chat/completions \
  --sizes 1024,8192,32768,131072

python benchmark/online.py \
  --url http://127.0.0.1:8080 \
  --requests 32 --concurrency 8 --max-tokens 256 \
  --output reports/online.json

python benchmark/expert_balance.py routing.jsonl \
  --experts 896 --output reports/expert-balance.json
```

Capture checkpoint and engine digests, hardware topology, CUDA/NCCL versions, concurrency, prompt distribution, TTFT p50/p95, inter-token latency, per-sequence decode rate, aggregate throughput, queue rejects, errors, peak HBM, and expert histograms. See [docs/benchmarking.md](docs/benchmarking.md).

## Deployment

For a development GPU:

```bash
VLLM_VERSION=<reviewed-version-or-digest> docker compose \
  -f deployment/docker-compose.dev.yml up --build
```

For NVL72, apply the namespace, read-only model PVC, launch ConfigMap, engine StatefulSet, and gateway manifests under `deployment/kubernetes/`. Replace image and artifact placeholders with reviewed digests. The model PVC and node labels are environment-specific.

Prometheus rules and a ServiceMonitor are in `deployment/monitoring/`. Alerts cover gateway 5xx rate, queue timeouts, and absence of successful completions.

## Configuration map

- `configs/dev.yaml` — single-GPU development profile.
- `configs/k3-nvl72.yaml` — 64-rank production candidate on a 72-GPU NVL72 domain.
- `configs/k3-nvl72-72rank.yaml` — explicit full-rack comparison profile.
- `configs/k3-nvl72-fp8-kv.yaml` — opt-in FP8 KV-cache experiment.
- `configs/k3-nvl72-nvfp4.yaml` — calibrated NVFP4 weight experiment.
- `configs/k3-release-gates.yaml` — K3 release assumptions to be replaced by official checkpoint facts.
- `configs/synthetic-release-gates.yaml` — tiny deterministic CI artifact profile.

## Repository layout

```text
src/k3_inference/       checkpoint, planner, gateway, admission, metrics, CLI
benchmark/              correctness, context, online, and routing benchmarks
configs/                development, deployment, release, and synthetic profiles
deployment/             Docker Compose, Kubernetes, Prometheus
docs/                   architecture, hardware, benchmarking, release runbook
scripts/                synthetic artifact and release-gate helpers
tests/                  control-plane and synthetic release-gate tests
```

## CI and quality bar

GitHub Actions installs the package, runs Ruff, executes pytest, validates the development configuration, and renders the production candidate command. Local tests cover checkpoint parsing, release-gate failures, planner behavior, topology validation, tier classification, multimodal reserves, and configuration errors.

## Accuracy boundary

Values such as approximately 2.8T parameters, 896 experts, top-16 routing, MXFP4/MXFP8 formats, one-million-token context, and 64+ accelerators are pre-release assumptions represented in configuration. The official model card and checkpoint metadata override them. No sustained tokens/sec number is claimed until measured on the target engine and NVL72 topology.

## License

Apache-2.0. See [LICENSE](LICENSE).
