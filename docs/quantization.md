# Quantization experiment track

The baseline K3 profile assumes a 4-bit MXFP4 checkpoint. These profiles are opt-in experiments; they do not replace `configs/k3-nvl72.yaml`.

## Experiment A: FP8 KV cache

`configs/k3-nvl72-fp8-kv.yaml` keeps the weights unchanged and stores the attention KV cache as FP8 E4M3. This is the first experiment to run because it targets long-context memory pressure without changing the model weights. Validate quality at every context tier, especially multimodal prompts and million-token prefill.

```bash
k3ctl validate-config configs/k3-nvl72-fp8-kv.yaml
k3ctl render-command configs/k3-nvl72-fp8-kv.yaml
```

For the checked-in Kubernetes engine, the same experiment can be selected by changing only
the runtime environment:

```bash
kubectl -n k3-inference set env statefulset/k3-engine \
  K3_KV_CACHE_DTYPE=fp8_e4m3 K3_QUANTIZATION= K3_MODEL_PATH=/models/Kimi-K3
```

The exact flag is passed as `--kv-cache-dtype fp8_e4m3`. Confirm that the reviewed vLLM build supports the requested dtype on the target GPU and that dynamic or checkpoint-provided scales are handled correctly.

## Experiment B: calibrated NVFP4 weights

`configs/k3-nvl72-nvfp4.yaml` points at a separately prepared NVFP4 checkpoint and uses FP8 KV cache. NVFP4 is still 4-bit; it is a different Blackwell-oriented representation, not a 3-bit compression. Do not point it at an MXFP4 directory. The checkpoint must be produced by a reviewed calibration pipeline and pass the same release gates plus quantization metadata checks.

The corresponding runtime selection is:

```bash
kubectl -n k3-inference set env statefulset/k3-engine \
  K3_KV_CACHE_DTYPE=fp8_e4m3 \
  K3_QUANTIZATION=nvfp4 \
  K3_MODEL_PATH=/models/Kimi-K3-nvfp4
```

## True sub-4-bit research

3-bit and 2-bit weight-only schemes can reduce raw storage further, but there is no production profile here because the correct format, kernels, calibration data, and MoE outlier policy are checkpoint- and engine-specific. A future profile must keep routers, embeddings, norms, attention projections, and demonstrably sensitive experts at higher precision unless evaluation proves otherwise.

## Promotion gates

Every quantization candidate is compared with the baseline on the same checkpoint revision, engine digest, hardware topology, prompt set, and random seeds:

- all deterministic correctness cases pass;
- task quality degradation stays within an agreed threshold;
- long-context and vision cases do not regress or OOM;
- TTFT, inter-token latency, throughput, and queue rejection rates are recorded;
- expert load histograms and all-to-all latency remain within the baseline envelope;
- the candidate survives restart, health, and rollback tests.

The result is an evidence-backed profile selection, not a launch-time `--quantization` guess.
