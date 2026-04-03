# Workbook-Derived Requirements Summary

This document extracts the workbook into an engineering source of truth for the repository.

## Project objective
Build a systems-focused portfolio project that demonstrates two measurable outcomes:

1. higher attention inference throughput with lower tail latency using a Triton fused-attention kernel
2. higher multi-GPU training throughput using PyTorch DDP plus NCCL-related communication overlap tuning

## Scope
### In scope
- single-GPU attention inference benchmarking
- Triton kernel development
- profiler-guided tuning
- PyTorch DDP training on 1, 2, and 4 GPUs
- NCCL-backed communication overlap tuning
- reproducible benchmark scripts
- plots, saved artifacts, and interview-friendly documentation

### Out of scope
- production inference serving platform
- general-purpose framework for every transformer shape
- quantization pipeline
- custom CUDA extension integrated into PyTorch
- distributed serving stack

## Milestones
1. Setup and project spec
2. Triton basics
3. Fused attention implementation and tuning
4. Distributed training baseline and tuning
5. Packaging, reproducibility, and interview assets

## Ordered task sequence
1. Write the problem statement and KPI definitions.
2. Lock the workload matrix and baseline rules.
3. Create the repository structure and environment checks.
4. Validate CUDA, Triton, and DDP launch paths.
5. Implement Triton learning kernels: vector add, fused softmax, matmul.
6. Build the PyTorch baseline attention path and benchmark harness.
7. Port and validate a constrained Triton fused-attention kernel.
8. Sweep kernel configs for short and long sequence workloads.
9. Build the GPT-like training baseline and naive DDP path.
10. Run 1 GPU, 2 GPU, and 4 GPU baselines.
11. Sweep `bucket_cap_mb` and validate communication/computation overlap.
12. Re-run tuned experiments and package evidence.
13. Finalize README, plots, and interview notes.
14. Perform a final sanity review so every claim maps to an artifact.

## Expected repository structure
- `README.md`
- `requirements.txt` and `pyproject.toml`
- `configs/`
- `docs/`
- `mlsys_opt/kernel_optimization/`
- `mlsys_opt/distributed_training/`
- `benchmarks/results/`
- `benchmarks/plots/`
- `profiling/`
- `scripts/`

## Expected benchmark outputs
### Inference
- baseline and optimized CSVs
- tokens/sec
- median latency
- P95 latency
- correctness delta
- profiler evidence
- plots for throughput and tail latency

### Distributed
- 1 GPU, 2 GPU, 4 GPU CSVs
- step time
- samples/sec or tokens/sec
- scaling efficiency
- bucket sweep results
- overlap timeline evidence
- plots for throughput and scaling

## Success metrics
- target inference uplift around **1.8x tokens/sec**
- target inference **37% P95 latency reduction**
- target multi-GPU throughput gain around **52%**
- all claims must keep hardware, dtype, workload, warmup, and methodology fixed

## Acceptance criteria
The project is complete when the repo contains:
- a written spec
- working code paths
- baseline results
- optimized results
- profiler evidence
- clean plots
- a README that traces each claim back to an artifact

## Risks and mitigations
- **Scope creep:** keep to one inference path and one training path.
- **Environment mismatch:** lock versions and run smoke tests first.
- **Unfair benchmarks:** fix workload, hardware, dtype, warmup, and timing methodology.
- **Incorrect kernel outputs:** validate correctness before sweeps.
- **Misdiagnosed bottleneck:** profile and isolate before tuning.
- **Overclaiming:** only report measurements that have proof artifacts.

## Explanation and presentation expectations
The project must be easy to explain in three modes:
- 30-second overview
- problem and bottleneck framing
- interview answer showing baseline → profile → tune → remeasure discipline
