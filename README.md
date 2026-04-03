# ML Systems Optimization Suite

A production-style ML systems optimization project with two linked performance tracks:

1. **Inference optimization** with a PyTorch attention baseline and a Triton fused-attention forward path.
2. **Distributed training optimization** with PyTorch DDP, NCCL-oriented tuning, and artifact-backed comparison workflows.

The repo is deliberately structured like an engineering deliverable instead of a notebook demo. It uses fixed configs, defensive runtime checks, saved benchmark artifacts, rank-aware logs, smoke tests, and reproducible command paths.

## What this project covers

### Inference optimization
- PyTorch baseline attention implementation
- Triton learning kernels and a constrained fused-attention forward kernel
- correctness validation against the baseline
- benchmark harness with warmup, repeated measurements, percentile latency, throughput, and CSV export
- kernel sweep support for tuning knobs

### Distributed training optimization
- GPT-like decoder-only model
- synthetic token data so the repo runs without external datasets
- baseline and tuned DDP training entrypoints
- benchmark orchestrator for baseline-to-tuned comparisons across GPU counts
- CPU/Gloo smoke path for first-run validation
- summary JSON plus consolidated CSV exports

### Optional low-level utilities
The `cpp/` folder contains optional C++/CUDA/NCCL utilities for device probing and an all-reduce microbenchmark. They are not required for the Python workflow but strengthen the systems story.

## Install

### 1. Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install PyTorch for your target machine
Install the correct PyTorch build for your CUDA runtime from the official selector first. On CPU-only machines, the default CPU wheel is fine. On GPU systems, do **not** rely on a generic `pip install torch` if you need a CUDA build.

### 3. Install this repo
```bash
pip install -r requirements.txt
pip install -e .
```

If you want Triton support and you are on a compatible Linux environment, install the optional GPU extra:

```bash
pip install -e .[gpu]
```

If Triton is not available from your environment or package index, follow the official Triton installation flow.

## First-run command order

Run these from the repo root in this exact order:

```bash
python scripts/install_check.py
pytest
python -m torch.distributed.run --standalone --nproc-per-node=2 -m mlsys_opt.distributed_training.ddp_smoke_test
```

If `install_check.py` reports both `cuda_available: true` and `triton_available: true`, continue with:

```bash
python -m mlsys_opt.kernel_optimization.validate_attention   --batch-size 2   --num-heads 8   --seq-len 128   --head-dim 64   --dtype fp16   --causal 1
```

Then run the benchmark workflow.

## Exact benchmark workflow

### Inference: baseline to optimized comparison
```bash
python -m mlsys_opt.kernel_optimization.benchmark_attention   --config configs/workloads.yaml   --mode baseline   --output benchmarks/results/inference/baseline_only_results.csv

python -m mlsys_opt.kernel_optimization.benchmark_attention   --config configs/workloads.yaml   --mode triton   --output benchmarks/results/inference/triton_only_results.csv

python -m mlsys_opt.kernel_optimization.benchmark_attention   --config configs/workloads.yaml   --mode compare   --output benchmarks/results/inference/final_inference_results.csv
```

Interpret only rows with `status=ok` as benchmark-valid. The benchmark CSV now records the config path, benchmark seed, device name, and visible CUDA device count for reproducibility.

### Distributed training: baseline to tuned comparison
```bash
python -m mlsys_opt.distributed_training.benchmark_distributed   --baseline-config configs/distributed/baseline.yaml   --tuned-config configs/distributed/tuned.yaml   --gpu-counts auto   --output benchmarks/results/distributed/final_ddp_results.csv
```

Interpret only rows with `status=ok` as performance-valid. Per-run JSON summaries include the config path and run seed.

### Plot generation
```bash
python scripts/make_plots.py
```

## CPU-only behavior
- `install_check.py` still works
- `pytest` still works
- the DDP smoke test still works with Gloo
- GPU benchmark commands write stable CSVs with `status=skipped` plus clear error messages instead of crashing

## What to inspect after a run
- `benchmarks/results/inference/*.csv`
- `benchmarks/results/distributed/*.csv`
- `benchmarks/results/distributed/*summary.json`
- `benchmarks/plots/inference/*.png`
- `benchmarks/plots/distributed/*.png`

## Quick validation checklist
- environment report prints repo root, config dir, torch version, CUDA visibility, and Triton support
- pytest passes
- DDP smoke test completes
- attention validation passes on a CUDA+Triton machine or exits cleanly with guidance otherwise
- benchmark commands always create output files
- only `status=ok` rows are used for claims
- saved artifacts include enough metadata to rerun the same configuration later

## Important limitations
- Triton fused attention is forward-only and intentionally limited to a constrained workload envelope
- supported attention shapes are not universal; this is a focused engineering benchmark repo, not a drop-in attention library
- distributed benchmarking is single-node oriented
- real speedup claims must be generated on the intended GPU hardware and backed by saved artifacts
