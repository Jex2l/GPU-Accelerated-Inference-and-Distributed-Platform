# ML Systems Optimization Suite

A production-style ML systems optimization project with two linked performance tracks:

1. **Inference optimization** with a PyTorch attention baseline and a Triton fused-attention forward path.
2. **Distributed training optimization** with PyTorch DDP, NCCL-oriented tuning, and artifact-backed comparison workflows.

The repo is deliberately structured like an engineering deliverable instead of a notebook demo. It uses fixed configs, defensive runtime checks, saved benchmark artifacts, rank-aware logs, smoke tests, and reproducible command paths.

## Table of contents
- [What this project covers](#what-this-project-covers)
- [Project structure](#project-structure)
- [Status and results](#status-and-results)
- [Install](#install)
- [First-run command order](#first-run-command-order)
- [Exact benchmark workflow](#exact-benchmark-workflow)
- [CPU-only behavior](#cpu-only-behavior)
- [What to inspect after a run](#what-to-inspect-after-a-run)
- [Quick validation checklist](#quick-validation-checklist)
- [Important limitations](#important-limitations)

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

## Project structure
Full file-by-file detail lives in [`docs/repo_structure.md`](docs/repo_structure.md); the execution flow of each track is described in [`docs/architecture.md`](docs/architecture.md). Short version:

- **`mlsys_opt/common/`** — shared utilities used by both tracks: deterministic seeding, environment/CUDA/Triton checks, benchmark timing statistics, path resolution, logging, and validation helpers.
- **`mlsys_opt/kernel_optimization/`** — the inference track: the PyTorch baseline attention implementation (`baselines/`), the Triton learning and fused-attention kernels (`triton_kernels/`), correctness validation against the baseline (`validate_attention.py`), the kernel config sweep tool (`sweep_kernel_configs.py`), and the benchmark harness (`benchmark_attention.py`).
- **`mlsys_opt/distributed_training/`** — the distributed track: a GPT-like decoder-only model (`models/`), synthetic token data (`synthetic_data.py`), DDP setup helpers (`ddp_utils.py`), baseline/tuned train entrypoints (`train_baseline.py`, `train_tuned.py`, `train_common.py`), the CPU/Gloo smoke test (`ddp_smoke_test.py`), and the baseline-to-tuned benchmark orchestrator (`benchmark_distributed.py`).
- **`cpp/`** — optional, not required for the Python workflow: `src/cuda_device_probe.cu` (device discovery) and `src/nccl_allreduce_bench.cu` (NCCL all-reduce microbenchmark), built via `cpp/CMakeLists.txt`.
- **`configs/`** — `workloads.yaml` (inference workload matrix and target goals), `kernel/final_kernel_config.yaml` (kernel choices and search space), `distributed/*.yaml` (baseline vs. tuned DDP settings).
- **`scripts/`** — `install_check.py` (environment report), `make_plots.py` (builds charts from saved CSVs), `build_repo_dump.py`, and shell launchers for the benchmark commands.
- **`benchmarks/`** — `results/inference/` and `results/distributed/` hold raw CSV/JSON benchmark output; `plots/inference/` and `plots/distributed/` hold generated charts. All four currently contain only `.gitkeep` placeholders — see [Status and results](#status-and-results).
- **`docs/`** — specification, methodology, and findings documents, including the structured-but-unfilled `*_findings.md` write-up targets, `metrics.md` (KPI formulas), `baseline_rules.md` (fairness rules for comparisons), and `troubleshooting.md`.
- **`tests/`** — unit tests, smoke tests, config validation tests, and GPU-skip correctness tests (run with `pytest`).

## Status and results
This repo ships methodology and tooling, not fabricated performance claims. As of this commit, no GPU benchmark run has been executed and checked in: `benchmarks/results/inference/`, `benchmarks/results/distributed/`, and both `benchmarks/plots/` directories contain only `.gitkeep` files, and [`docs/inference_findings.md`](docs/inference_findings.md) / [`docs/distributed_findings.md`](docs/distributed_findings.md) are still the structured-but-empty templates meant to hold measured numbers after a real run (see each file's "Safe resume policy" — numbers are only written in once a CSV/JSON artifact backs them).

The *target* goals the project is benchmarking against, defined in [`configs/workloads.yaml`](configs/workloads.yaml) metadata (not yet measured results):
- inference throughput improvement goal: **1.8x** tokens/sec over the PyTorch baseline
- inference P95 latency reduction goal: **37%**
- distributed training throughput gain goal: **52%**

Once `benchmark_attention.py` / `benchmark_distributed.py` are run on the target hardware (primary: 1x/4x NVIDIA A100 40GB; stretch: H100/H200, per `docs/project_spec.md`), the resulting CSVs and `scripts/make_plots.py` charts are the only acceptable source for real numbers in the findings docs and here.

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
