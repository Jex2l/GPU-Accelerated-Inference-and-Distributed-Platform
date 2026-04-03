# Project Specification — ML Systems Optimization Suite

## 1. Objective
Build a benchmark-backed ML systems project that demonstrates two measurable outcomes:

1. a faster attention inference path using a Triton fused-attention kernel
2. a faster multi-GPU training path using PyTorch DDP plus NCCL-backed communication tuning

The project is portfolio-oriented, but it is engineered like a small production codebase: config driven, benchmark disciplined, failure aware, and documentation complete.

## 2. Problem statement
Transformer performance is often limited by two distinct systems bottlenecks.

### Inference bottleneck
Attention can be slowed by repeated kernel launches and high intermediate memory traffic from the classic QKᵀ → softmax → PV sequence.

### Training bottleneck
Multi-GPU training can be slowed when gradient communication remains on the critical path and overlap between backward compute and all-reduce is poor.

This project studies both bottlenecks directly instead of hiding them behind a high-level training notebook.

## 3. Scope
### In scope
- single-GPU decoder-style attention inference
- Triton kernel development and tuning
- correctness validation against a PyTorch baseline
- benchmark harnesses with warmup and repeated measurement
- single-node DDP training on 1, 2, and 4 GPUs
- bucket-size tuning and overlap analysis
- profiler-friendly execution paths
- plot generation and saved benchmark artifacts

### Non-goals
- full inference serving stack
- custom CUDA PyTorch extension
- universal support for every model shape
- quantization or sparsity pipelines
- multi-node orchestration
- dataset engineering for production corpora

## 4. Assumptions
### Hardware assumptions
- primary target: NVIDIA A100 40GB
- stretch target: H100 or H200
- inference can run on a single modern CUDA GPU
- distributed experiments are single node with NCCL-capable GPUs

### Software assumptions
- Python 3.10+
- recent PyTorch 2.x build with CUDA enabled
- Triton available on Linux for the fused-attention path
- CUDA driver compatible with the chosen PyTorch build
- `torchrun` available for DDP launch

### Workload assumptions
#### Inference
- decoder-style attention
- sequence lengths: 128, 256, 512, 1024, 2048
- batch sizes: 1, 2, 4, 8
- head dimensions: 64, 128
- dtypes: fp16 and bf16
- causal and non-causal modes

#### Training
- GPT-like decoder-only model
- fixed model size across comparisons
- synthetic token data to isolate communication overhead
- fixed precision, optimizer, and sequence length inside each comparison

## 5. Baseline definitions
### Inference baseline
A clean PyTorch reference path built from explicit matmul, masking, softmax, and value aggregation. It intentionally preserves intermediate tensors so the optimization story remains meaningful.

### Distributed baseline
A naive or near-default DDP setup with fixed model, batch size, precision, and steps. The tuned path may adjust validated knobs such as `bucket_cap_mb` and `gradient_as_bucket_view`, but must not silently change the workload.

## 6. Success metrics
### Inference KPIs
- tokens/sec
- mean latency
- median latency
- P95 latency
- peak memory if measurable
- correctness deltas versus baseline

### Distributed KPIs
- step time
- samples/sec
- tokens/sec
- scaling efficiency
- communication share when profiler data is available

## 7. Acceptance criteria
The project is complete when it contains:
- a written specification
- environment checks and smoke tests
- baseline and optimized implementations
- benchmark CSV outputs
- profiler-friendly execution paths
- plot generation scripts
- documentation explaining methodology, risks, findings, and limitations

## 8. Benchmark methodology
- fixed seeds where practical
- separate warmup and timed iterations
- same dtype and same workload for each compared pair
- same batch size and model size for distributed comparisons
- one output row per run per workload
- saved raw artifacts before summarizing speedups

## 9. Known constraints
- Triton fused attention is forward only
- head dimensions are intentionally constrained to power-of-two sizes, with primary support for 64 and 128
- single-node DDP only
- benchmark results in this repo are empty until executed on target hardware; the repo ships methodology and tooling, not fabricated performance claims

## 10. Risks and mitigations
### Scope creep
Keep one inference path and one training path. Avoid adding unrelated optimizations before the baseline is fully measured.

### Environment mismatch
Run `scripts/install_check.py` and `ddp_smoke_test.py` before real benchmarks.

### Unfair comparisons
Keep hardware, dtype, warmup count, and workloads fixed. Save config files alongside results.

### Incorrect fast path
Always validate optimized output against the baseline before sweeps and before final claims.

### Misdiagnosed bottleneck
Use synthetic training data first so dataloader noise does not get misreported as NCCL tuning.
