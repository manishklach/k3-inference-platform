# Benchmark methodology

`benchmark/online.py` measures streaming TTFT and decode throughput. Use fixed prompts, fixed generation limits, warm-up requests, and report p50/p95 rather than a single average. `benchmark/context_sweep.py` exercises the prefill path at tier boundaries. `benchmark/correctness.py` is deterministic at temperature zero and supports exact, contains and regex expectations.

For each run capture commit, checkpoint digest, engine digest, hardware topology, CUDA/NCCL versions, concurrency, prompt distribution, input/output token counts, queue time, TTFT, inter-token latency, errors, peak HBM and expert-routing histograms. Compare configurations only when those fields are held constant.
