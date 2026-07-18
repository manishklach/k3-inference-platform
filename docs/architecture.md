# K3 serving architecture

The platform has four deliberately separate planes:

1. **Artifact plane** — `k3ctl inspect` reads Safetensors headers and repository metadata without loading weights. `validate-checkpoint` applies release gates for parameter count, expert topology, context length, tokenizer, chat template and license.
2. **Capacity/launch plane** — `k3ctl plan` calculates effective weight bytes, usable HBM, rank bytes and headroom. `render-command` produces a reviewable vLLM command. The checked-in NVL72 manifest requests one 64-GPU tightly coupled domain.
3. **Traffic plane** — the FastAPI gateway is OpenAI-compatible, admits requests into context/concurrency tiers, reserves multimodal tokens conservatively, applies queue timeouts and forwards streaming or non-streaming responses.
4. **Evidence plane** — Prometheus metrics, correctness tests, context sweeps, online load tests and expert-routing traces provide evidence for promotion. A green synthetic CI run is a control-plane check, not proof that K3 weights are correct.

The default production topology is TP8 × DP8 with expert parallelism enabled. The remaining eight NVL72 accelerators are intentionally capacity reserve for failure recovery, observability overhead and future experiments; `configs/k3-nvl72-72rank.yaml` is available for a full-rack 72-rank experiment only after the engine supports that placement.

## Request lifecycle

```text
client -> gateway -> token estimate/tier -> semaphore -> upstream vLLM
       <- OpenAI response/stream <- metrics (TTFT, latency, status, queue rejects)
```

No tokenizer-free estimate is used for billing or model correctness. It is an admission safety bound until the production tokenizer is loaded.
