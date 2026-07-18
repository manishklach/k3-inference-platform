# NVL72 deployment notes

K3 is a memory-capacity and communication problem before it is a raw FLOPS problem. The planner treats weight storage, checkpoint overhead and reserved HBM as first-order constraints, then reports an ideal weight-streaming ceiling only as an upper bound.

The 64-rank profile uses TP8 × DP8. Expert parallelism and EPLB are enabled because sparse MoE routing makes expert placement and hot-expert movement material to tail latency. The 72-rank config is kept as an explicit comparison point, not silently selected by the planner.

Before production, validate:

- GPU visibility and peer-to-peer links (`nvidia-smi topo -m`, NCCL tests, NVLink counters).
- HBM headroom during prefill, decode and multimodal requests.
- KV-cache page size, prefix-cache hit rate and fragmentation at each context tier.
- expert load histograms and all-to-all latency under adversarial prompts.
- failure behavior when one accelerator, one process or the model PVC disappears.

The repo does not invent K3 architecture internals. Those values belong in the release inventory and model card once the weights arrive.
