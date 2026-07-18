# K3 release-day runbook

## 1. Freeze inputs

Record the exact Hugging Face revision or artifact digest, engine container digest, CUDA/NCCL versions, GPU firmware and the config git commit. Do not use a mutable `main` or `latest` tag.

## 2. Inspect and gate the checkpoint

```bash
k3ctl inspect /models/Kimi-K3 --output artifacts/k3-inventory.json
k3ctl validate-checkpoint /models/Kimi-K3 --profile configs/k3-release-gates.yaml --output artifacts/k3-gate.json
```

The gate must pass. If the checkpoint differs from the assumptions in `configs/k3-release-gates.yaml`, update the profile from the official model card and review the capacity plan.

## 3. Plan and launch a canary

```bash
k3ctl plan configs/k3-nvl72.yaml --inventory artifacts/k3-inventory.json --output artifacts/k3-plan.json
k3ctl render-command configs/k3-nvl72.yaml
kubectl apply -f deployment/kubernetes/namespace.yaml
kubectl apply -f deployment/kubernetes/pvc.yaml deployment/kubernetes/launch-configmap.yaml
kubectl apply -f deployment/kubernetes/k3-nvl72-engine.yaml
kubectl rollout status statefulset/k3-engine -n k3-inference --timeout=60m
```

Verify `/health`, `/metrics`, NCCL logs and HBM usage. A pod that schedules 64 GPUs across nodes is a hard stop.

## 4. Correctness and performance gates

Run `benchmark/correctness.py` against a fixed JSONL suite covering text, tool-call formatting, long context and vision placeholders. Then run `benchmark/context_sweep.py` and `benchmark/online.py` at concurrency 1, 8, 32 and the intended tier limits. Record TTFT p50/p95, inter-token latency, per-sequence decode rate, aggregate throughput, error rate, queue rejects and peak HBM.

Promotion requires all correctness cases to pass, no unexplained 5xx responses, no OOM/restarts, and a signed report comparing the 64-rank candidate with the 72-rank experiment. Sustained tokens/sec is measured—not inferred from HBM bandwidth.

## Rollback

Keep the previous engine and checkpoint digests available. Roll back the StatefulSet image/config, drain the gateway, and preserve the failed pod logs plus reports before cleanup.
