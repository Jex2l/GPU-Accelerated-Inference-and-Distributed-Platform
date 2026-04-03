# Full Repository Dump

## .gitignore

```
# Python
__pycache__/
*.py[cod]
*.so
.venv/
venv/
.env
.pytest_cache/
.mypy_cache/
.ruff_cache/
coverage.xml
htmlcov/

# Build artifacts
build/
dist/
*.egg-info/
compile_commands.json
CMakeCache.txt
CMakeFiles/
cmake-build-*/
*.o
*.a

# Benchmark outputs
benchmarks/results/**/*.csv
benchmarks/results/**/*.json
benchmarks/results/**/*.md
benchmarks/plots/**/*.png
profiling/**/*.qdrep
profiling/**/*.nsys-rep
profiling/**/*.ncu-rep
profiling/**/*.json
profiling/**/*.txt

# Editors / OS
.DS_Store
.vscode/
.idea/

# Jupyter
.ipynb_checkpoints/

```

## .pytest_cache/.gitignore

```
# Created by pytest automatically.
*

```

## .pytest_cache/CACHEDIR.TAG

```
Signature: 8a477f597d28d172789f06886806bc55
# This file is a cache directory tag created by pytest.
# For information about cache directory tags, see:
#	https://bford.info/cachedir/spec.html

```

## .pytest_cache/README.md

```
# pytest cache directory #

This directory contains data from the pytest's cache plugin,
which provides the `--lf` and `--ff` options, as well as the `cache` fixture.

**Do not** commit this to version control.

See [the docs](https://docs.pytest.org/en/stable/how-to/cache.html) for more information.

```

## .pytest_cache/v/cache/nodeids

```
[
  "tests/test_attention_baseline.py::test_manual_attention_noncausal_differs_from_causal",
  "tests/test_attention_baseline.py::test_manual_attention_output_shape_cpu",
  "tests/test_benchmarking_utils.py::test_benchmark_callable_cpu",
  "tests/test_configs.py::test_distributed_configs_exist",
  "tests/test_configs.py::test_workload_config_exists_and_loads",
  "tests/test_ddp_config.py::test_tuned_bucket_cap_set",
  "tests/test_distributed_helpers.py::test_parse_gpu_counts_auto",
  "tests/test_distributed_helpers.py::test_parse_gpu_counts_explicit",
  "tests/test_gpt_like.py::test_gpt_like_forward_shape",
  "tests/test_io.py::test_write_csv_unions_fieldnames",
  "tests/test_scripts.py::test_install_check_script_runs",
  "tests/test_scripts.py::test_make_plots_script_runs_without_results",
  "tests/test_validation.py::test_invalid_head_dim_raises",
  "tests/test_validation.py::test_parse_dtype_known_values",
  "tests/test_validation.py::test_tolerance_lookup",
  "tests/test_workloads.py::test_load_workloads_smoke_only_excludes_stretch"
]
```

## Makefile

```
PYTHON ?= python
PACKAGE := mlsys_opt

.PHONY: help install check test lint smoke inference-bench attention-validate ddp-smoke ddp-bench plots compile-cpp repo-dump

help:
	@echo "Targets:"
	@echo "  install             Install Python dependencies"
	@echo "  check               Run environment checks"
	@echo "  test                Run pytest"
	@echo "  smoke               Run CPU-safe smoke tests"
	@echo "  inference-bench     Run inference benchmark harness"
	@echo "  attention-validate  Run correctness validation"
	@echo "  ddp-smoke           Run DDP smoke test via torch.distributed.run"
	@echo "  ddp-bench           Run distributed benchmark orchestrator"
	@echo "  plots               Generate inference and distributed plots"
	@echo "  compile-cpp         Configure and build optional C++ / CUDA tools"
	@echo "  repo-dump           Rebuild full repository dump markdown"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

check:
	$(PYTHON) scripts/install_check.py

test:
	pytest

smoke:
	$(PYTHON) -m pytest tests/test_attention_baseline.py tests/test_gpt_like.py tests/test_configs.py tests/test_validation.py tests/test_scripts.py tests/test_workloads.py tests/test_distributed_helpers.py

inference-bench:
	$(PYTHON) -m mlsys_opt.kernel_optimization.benchmark_attention --config configs/workloads.yaml --mode compare --output benchmarks/results/inference/final_inference_results.csv

attention-validate:
	$(PYTHON) -m mlsys_opt.kernel_optimization.validate_attention --batch-size 2 --num-heads 8 --seq-len 128 --head-dim 64 --dtype fp16 --causal 1

ddp-smoke:
	$(PYTHON) -m torch.distributed.run --standalone --nproc-per-node=2 -m mlsys_opt.distributed_training.ddp_smoke_test

ddp-bench:
	$(PYTHON) -m mlsys_opt.distributed_training.benchmark_distributed --baseline-config configs/distributed/baseline.yaml --tuned-config configs/distributed/tuned.yaml --gpu-counts auto --output benchmarks/results/distributed/final_ddp_results.csv

plots:
	$(PYTHON) scripts/make_plots.py

compile-cpp:
	cmake -S cpp -B cpp/build
	cmake --build cpp/build -j

repo-dump:
	$(PYTHON) scripts/build_repo_dump.py

```

## README.md

```
# ML Systems Optimization Suite

A production-style ML systems portfolio project with two benchmark-backed optimization tracks:

1. **Inference optimization** using a PyTorch baseline and a Triton fused-attention forward kernel.
2. **Distributed training optimization** using PyTorch DDP with NCCL-backed communication overlap tuning.

The repository is intentionally organized like an engineering artifact, not a notebook demo. It keeps baselines and optimized paths separate, uses fixed configs, saves benchmark outputs to CSV, supports smoke checks, and includes proof-oriented documentation for interviews and resume claims.

## Why this repo exists

Modern transformer workloads are frequently bottlenecked by one of two things:

- **Inference:** repeated memory traffic and kernel-launch overhead in attention.
- **Training:** communication cost and overlap behavior in multi-GPU all-reduce.

This project studies both directly. The goal is not to build a serving platform or a massive training framework. The goal is to produce a tightly scoped, benchmarkable, reproducible systems project that demonstrates kernel reasoning, fair measurement, and distributed-training tuning discipline.

## What is inside

### 1) Inference optimization
The inference track provides:

- a manual PyTorch attention baseline
- Triton learning kernels for vector add, fused softmax, and matmul
- a Triton fused-attention forward kernel for constrained decoder-style workloads
- correctness validation against the baseline
- a benchmark harness with warmup, repeated measurements, percentile latency, and CSV export
- a kernel-config sweep script for block sizes, warps, and stages

### 2) Distributed training optimization
The distributed track provides:

- a small GPT-like decoder-only model in PyTorch
- a synthetic token batch generator so experiments run without external datasets
- a baseline DDP training path
- a tuned DDP path with validated options such as `bucket_cap_mb`, `gradient_as_bucket_view`, AMP, and static-graph mode where applicable
- a benchmark orchestrator that runs one or more GPU-count experiments through `torch.distributed.run`
- a CPU/Gloo-compatible smoke path for environment validation
- rank-aware logging and summary CSV/JSON exports

### Optional C++ / CUDA / NCCL utilities
The `cpp/` folder includes two optional utilities:

- `cuda_device_probe.cu` for low-level device visibility checks
- `nccl_allreduce_bench.cu` for a lightweight NCCL all-reduce microbenchmark

These are not required for the Python benchmark flow, but they strengthen the repo as a systems portfolio project and satisfy the multi-language tooling story cleanly.

## Production-grade design choices

In this repository, “production-grade” means:

- fixed configuration files instead of hidden notebook state
- strong input validation and clear runtime errors
- environment checks before expensive launches
- deterministic seeds where practical
- rank-aware logging for distributed code
- consistent CSV and JSON schemas for results
- no benchmark claims without saved artifacts
- support for CPU-safe smoke tests and graceful Triton/CUDA skips
- subprocess orchestration that records failures and skips instead of silently dropping them

## Repository quickstart

### 1. Create a Python environment
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install PyTorch and the repo
Use the PyTorch install command appropriate for your CUDA runtime from the official selector, then install this repository:

```bash
pip install -r requirements.txt
pip install -e .
```

If Triton is not available from your package index, follow the source-install workflow in the Triton docs.

### 3. Verify the environment
```bash
python scripts/install_check.py
```

### 4. Run CPU-safe tests
```bash
pytest
```

### 5. Run the DDP connectivity smoke test
```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m mlsys_opt.distributed_training.ddp_smoke_test
```

If you only have one visible GPU, reduce `--nproc-per-node` to `1`. If you are on CPU only, the same command still validates multi-process setup with Gloo.

### 6. Run inference validation
```bash
python -m mlsys_opt.kernel_optimization.validate_attention   --batch-size 2   --num-heads 8   --seq-len 128   --head-dim 64   --dtype fp16   --causal 1
```

### 7. Run the inference benchmark harness
```bash
python -m mlsys_opt.kernel_optimization.benchmark_attention   --config configs/workloads.yaml   --mode compare   --output benchmarks/results/inference/final_inference_results.csv
```

### 8. Run the distributed baseline and tuned experiments
```bash
python -m mlsys_opt.distributed_training.benchmark_distributed   --baseline-config configs/distributed/baseline.yaml   --tuned-config configs/distributed/tuned.yaml   --gpu-counts auto   --output benchmarks/results/distributed/final_ddp_results.csv
```

### 9. Generate plots
```bash
python scripts/make_plots.py
```

## Core limitations

- The Triton fused-attention kernel is a **forward-only** implementation focused on a constrained shape set that is realistic for interview discussion and repeatable benchmarking.
- Supported head dimensions are intentionally limited to small powers of two, with the primary tested targets being **64** and **128**.
- This repo does **not** claim universal support for every attention layout, every kernel schedule, or every multi-node setup.
- The distributed benchmark focuses on **single-node multi-GPU** DDP with NCCL, which is the right scope for a serious portfolio project.
- The automated distributed benchmark expects CUDA for meaningful performance runs. On CPU-only machines it records skipped rows with a clear explanation instead of pretending the benchmark is valid.

## Recommended benchmark discipline

- Keep dtype, hardware, seed, warmup count, timed iterations, and workload shapes fixed between baseline and optimized runs.
- Save raw artifacts before summarizing results.
- Re-run the exact same config at least twice on the target machine before using any number in a resume bullet.
- Use profiler traces to confirm that the bottleneck you think you improved is the one that actually moved.

## Documentation map

- `docs/project_spec.md` – full engineering specification
- `docs/metrics.md` – KPI definitions and formulas
- `docs/baseline_rules.md` – fairness rules for benchmark comparisons
- `docs/inference_findings.md` – how to document kernel observations
- `docs/distributed_findings.md` – how to document DDP tuning results
- `docs/interview_notes.md` – concise talking points for recruiting screens and interviews
- `docs/release_checklist.md` – final hardening and release-readiness checklist
- `docs/troubleshooting.md` – common failure modes and recovery steps
- `WORKBOOK_REQUIREMENTS_SUMMARY.md` – workbook-derived source-of-truth summary used to shape this repo

## Suggested first serious run

1. `python scripts/install_check.py`
2. `pytest`
3. `python -m torch.distributed.run --standalone --nproc-per-node=2 -m mlsys_opt.distributed_training.ddp_smoke_test`
4. `python -m mlsys_opt.kernel_optimization.validate_attention ...`
5. `python -m mlsys_opt.kernel_optimization.benchmark_attention --mode compare ...`
6. `python -m mlsys_opt.distributed_training.benchmark_distributed --gpu-counts auto ...`
7. `python scripts/make_plots.py`

That order keeps the risk low: verify environment first, then correctness, then smoke test distributed connectivity, then benchmarks, then plots.

```

## WORKBOOK_REQUIREMENTS_SUMMARY.md

```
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

```

## benchmarks/plots/distributed/.gitkeep

```

```

## benchmarks/plots/inference/.gitkeep

```

```

## benchmarks/results/distributed/.gitkeep

```

```

## benchmarks/results/inference/.gitkeep

```

```

## configs/distributed/baseline.yaml

```
run:
  seed: 17
  steps: 30
  warmup_steps: 5
  grad_accum_steps: 1
  log_every: 5
  summary_output_dir: benchmarks/results/distributed
  run_name: baseline
  amp_dtype: fp16
  detect_anomaly: false
  ddp:
    backend: nccl
    bucket_cap_mb: null
    gradient_as_bucket_view: false
    static_graph: false
    find_unused_parameters: false

model:
  vocab_size: 50304
  seq_len: 512
  embed_dim: 512
  num_heads: 8
  num_layers: 6
  mlp_ratio: 4.0
  dropout: 0.0

optimizer:
  lr: 0.0003
  betas: [0.9, 0.95]
  weight_decay: 0.01
  grad_clip_norm: 1.0

data:
  micro_batch_size: 8

```

## configs/distributed/tuned.yaml

```
run:
  seed: 17
  steps: 30
  warmup_steps: 5
  grad_accum_steps: 1
  log_every: 5
  summary_output_dir: benchmarks/results/distributed
  run_name: tuned
  amp_dtype: fp16
  detect_anomaly: false
  ddp:
    backend: nccl
    bucket_cap_mb: 6
    gradient_as_bucket_view: true
    static_graph: true
    find_unused_parameters: false

model:
  vocab_size: 50304
  seq_len: 512
  embed_dim: 512
  num_heads: 8
  num_layers: 6
  mlp_ratio: 4.0
  dropout: 0.0

optimizer:
  lr: 0.0003
  betas: [0.9, 0.95]
  weight_decay: 0.01
  grad_clip_norm: 1.0

data:
  micro_batch_size: 8

```

## configs/kernel/final_kernel_config.yaml

```
defaults:
  support_head_dims: [64, 128]
  max_seq_len: 2048
  candidate_configs:
    - {block_m: 64,  block_n: 64,  num_warps: 4, num_stages: 2}
    - {block_m: 64,  block_n: 128, num_warps: 4, num_stages: 3}
    - {block_m: 128, block_n: 64,  num_warps: 8, num_stages: 2}
    - {block_m: 128, block_n: 128, num_warps: 8, num_stages: 3}
  recommended:
    short_sequences:
      block_m: 64
      block_n: 64
      num_warps: 4
      num_stages: 2
    long_sequences:
      block_m: 128
      block_n: 64
      num_warps: 8
      num_stages: 2
    long_sequences_bf16:
      block_m: 128
      block_n: 128
      num_warps: 8
      num_stages: 3

```

## configs/workloads.yaml

```
metadata:
  project_name: ML Systems Optimization Suite
  target_hardware: "Primary: 1x or 4x NVIDIA A100 40GB; Stretch: H100/H200"
  inference_goal_tokens_per_sec_improvement: 1.8
  inference_goal_p95_latency_reduction: 0.37
  training_goal_throughput_gain: 0.52
  default_num_heads: 8
  default_warmup: 25
  default_iterations: 100

workloads:
  smoke:
    - name: smoke_s128_b1_h8_d64_fp16_causal
      batch_size: 1
      num_heads: 8
      seq_len: 128
      head_dim: 64
      dtype: fp16
      causal: true
    - name: smoke_s256_b2_h8_d64_fp16_noncausal
      batch_size: 2
      num_heads: 8
      seq_len: 256
      head_dim: 64
      dtype: fp16
      causal: false

  standard:
    - name: std_s512_b2_h8_d64_fp16_causal
      batch_size: 2
      num_heads: 8
      seq_len: 512
      head_dim: 64
      dtype: fp16
      causal: true
    - name: std_s1024_b4_h8_d64_fp16_causal
      batch_size: 4
      num_heads: 8
      seq_len: 1024
      head_dim: 64
      dtype: fp16
      causal: true
    - name: std_s1024_b4_h8_d64_bf16_causal
      batch_size: 4
      num_heads: 8
      seq_len: 1024
      head_dim: 64
      dtype: bf16
      causal: true
    - name: std_s512_b2_h8_d128_fp16_noncausal
      batch_size: 2
      num_heads: 8
      seq_len: 512
      head_dim: 128
      dtype: fp16
      causal: false

  stretch:
    - name: stretch_s2048_b2_h8_d128_fp16_causal
      batch_size: 2
      num_heads: 8
      seq_len: 2048
      head_dim: 128
      dtype: fp16
      causal: true
    - name: stretch_s2048_b1_h16_d64_bf16_causal
      batch_size: 1
      num_heads: 16
      seq_len: 2048
      head_dim: 64
      dtype: bf16
      causal: true

```

## cpp/CMakeLists.txt

```
cmake_minimum_required(VERSION 3.21)
project(mlsys_opt_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_device_probe src/cuda_device_probe.cu)
target_link_libraries(cuda_device_probe PRIVATE CUDA::cudart)

find_path(NCCL_INCLUDE_DIR nccl.h)
find_library(NCCL_LIBRARY nccl)

if (NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
  add_executable(nccl_allreduce_bench src/nccl_allreduce_bench.cu)
  target_include_directories(nccl_allreduce_bench PRIVATE ${NCCL_INCLUDE_DIR})
  target_link_libraries(nccl_allreduce_bench PRIVATE CUDA::cudart ${NCCL_LIBRARY})
else()
  message(WARNING "NCCL headers or library not found; nccl_allreduce_bench target will not be built.")
endif()

```

## cpp/src/cuda_device_probe.cu

```
#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t err = call;                                                      \
    if (err != cudaSuccess) {                                                    \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;       \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

int main() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  std::cout << "Visible CUDA devices: " << device_count << std::endl;
  for (int i = 0; i < device_count; ++i) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
    std::cout << "Device " << i << ": " << prop.name
              << " | compute capability " << prop.major << "." << prop.minor
              << " | totalGlobalMem=" << (prop.totalGlobalMem / (1024 * 1024)) << " MiB"
              << " | multiProcessorCount=" << prop.multiProcessorCount
              << std::endl;
  }
  return 0;
}

```

## cpp/src/nccl_allreduce_bench.cu

```
#include <cuda_runtime.h>
#include <nccl.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t err = call;                                                      \
    if (err != cudaSuccess) {                                                    \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;       \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

#define NCCL_CHECK(call)                                                         \
  do {                                                                           \
    ncclResult_t err = call;                                                     \
    if (err != ncclSuccess) {                                                    \
      std::cerr << "NCCL error: " << ncclGetErrorString(err) << std::endl;       \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

int main() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count < 2) {
    std::cerr << "Need at least 2 visible CUDA devices for NCCL all-reduce benchmark." << std::endl;
    return EXIT_FAILURE;
  }

  const size_t elements = 1 << 20;
  std::vector<float*> buffers(device_count, nullptr);
  std::vector<cudaStream_t> streams(device_count);
  std::vector<int> device_ids(device_count);
  for (int i = 0; i < device_count; ++i) {
    device_ids[i] = i;
    CUDA_CHECK(cudaSetDevice(i));
    CUDA_CHECK(cudaMalloc(&buffers[i], elements * sizeof(float)));
    CUDA_CHECK(cudaMemset(buffers[i], 0, elements * sizeof(float)));
    CUDA_CHECK(cudaStreamCreate(&streams[i]));
  }

  std::vector<ncclComm_t> comms(device_count);
  NCCL_CHECK(ncclCommInitAll(comms.data(), device_count, device_ids.data()));

  for (int warmup = 0; warmup < 5; ++warmup) {
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < device_count; ++i) {
      NCCL_CHECK(ncclAllReduce(
          buffers[i], buffers[i], elements, ncclFloat, ncclSum, comms[i], streams[i]));
    }
    NCCL_CHECK(ncclGroupEnd());
    for (int i = 0; i < device_count; ++i) {
      CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    }
  }

  const int iterations = 20;
  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter < iterations; ++iter) {
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < device_count; ++i) {
      NCCL_CHECK(ncclAllReduce(
          buffers[i], buffers[i], elements, ncclFloat, ncclSum, comms[i], streams[i]));
    }
    NCCL_CHECK(ncclGroupEnd());
    for (int i = 0; i < device_count; ++i) {
      CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    }
  }
  auto end = std::chrono::high_resolution_clock::now();
  double avg_ms = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
  std::cout << "Average NCCL all-reduce latency over " << iterations << " iterations: "
            << avg_ms << " ms" << std::endl;

  for (int i = 0; i < device_count; ++i) {
    CUDA_CHECK(cudaSetDevice(i));
    CUDA_CHECK(cudaFree(buffers[i]));
    CUDA_CHECK(cudaStreamDestroy(streams[i]));
    NCCL_CHECK(ncclCommDestroy(comms[i]));
  }

  return 0;
}

```

## docs/architecture.md

```
# Architecture

## Inference track
`benchmark_attention.py` loads the workload matrix, builds Q/K/V tensors, runs the PyTorch baseline and optionally the Triton fused-attention path, validates correctness, and writes structured benchmark rows to CSV.

## Distributed track
`benchmark_distributed.py` launches baseline and tuned training runs through `torchrun`, collects each run's JSON summary, and emits a combined comparison CSV suitable for plotting.

## Shared utilities
Common utilities provide:
- deterministic seeds
- environment checks
- benchmark statistics
- path handling
- logging
- validation

## Why the code is separated this way
This structure keeps:
- baseline code separate from optimized code
- kernel code separate from benchmark code
- training logic separate from orchestration
- artifact generation separate from measurement

```

## docs/baseline_rules.md

```
# Baseline Rules

A benchmark is only credible when the baseline is locked before tuning starts.

## Inference baseline rules
- Use the same `batch_size`, `num_heads`, `seq_len`, `head_dim`, `dtype`, and causal mode for both paths.
- Warmup count and timed iterations must match exactly.
- The PyTorch baseline must remain a clear reference implementation and must not silently swap to a different optimized kernel without being documented.
- Report correctness deltas before reporting speedups.

## Distributed baseline rules
- Keep the model architecture fixed.
- Keep sequence length and micro-batch size fixed for a comparison pair.
- Keep AMP dtype fixed.
- Change only one tuning dimension at a time when isolating impact.
- Bucket sweeps must hold all other training knobs constant.

## Reporting rules
- Do not mix runs from different hardware in one speedup claim.
- Do not compare a cold run against a warm cached run.
- Do not use the best baseline run against the average tuned run or vice versa.
- Save raw outputs and command lines before summarizing.

```

## docs/correctness_report.md

```
# Correctness Report

This file is the target location for saved attention correctness summaries.

## Required fields
- workload name
- batch size
- num heads
- sequence length
- head dimension
- dtype
- causal flag
- max absolute error
- mean absolute error
- relative L2 error
- pass / fail result
- tolerance used

Populate this file from the output of `mlsys_opt.kernel_optimization.validate_attention`.

```

## docs/ddp_tuning_notes.md

```
# DDP Tuning Notes

The primary tuning knob in this repo is `bucket_cap_mb`.

## Why this knob matters
Smaller buckets can start all-reduce earlier in backward, which may increase communication/computation overlap. If buckets become too small, communication overhead can rise and offset the benefit.

## Secondary knobs in scope
- `gradient_as_bucket_view`
- `static_graph`
- AMP dtype
- effective batch size

## What not to do
Do not change the model, the sequence length, and the dtype all at once and then claim the gain came from DDP tuning.

```

## docs/distributed_findings.md

```
# Distributed Training Findings

Use this document after running the DDP benchmark suite.

## Baseline
Record:
- 1 GPU throughput
- 2 GPU naive throughput
- 4 GPU naive throughput
- step-time summaries
- any evidence that communication is on the critical path

## Tuning path
Record:
- bucket sweep results
- chosen `bucket_cap_mb`
- whether `gradient_as_bucket_view` helped
- whether `static_graph` was safe and useful for the fixed workload

## What actually moved
Distinguish between:
- real communication/computation overlap improvements
- improved step stability
- changes caused by AMP or batch differences rather than DDP tuning

## Scaling efficiency
Include 2 GPU and 4 GPU scaling efficiency and note where scaling stopped being close to linear.

## Bottlenecks that remained
State explicitly if:
- optimizer step stayed visible
- synthetic input was not actually the bottleneck
- communication remained significant even after tuning
- memory pressure limited batch size before communication did

## Safe resume policy
Only use numbers that have:
- saved summary CSV / JSON
- fixed configuration
- hardware details documented
- a clear baseline pair

```

## docs/inference_findings.md

```
# Inference Findings

Use this document after benchmark runs to record the measured story behind the Triton attention path.

## What changed
Summarize the final optimized path relative to the PyTorch baseline:
- fused score / softmax / value accumulation path
- reduced intermediate memory traffic
- reduced kernel-launch overhead
- tuned tile sizes and warp counts

## Best-performing workloads
Document the workloads where the Triton path wins most clearly.

## Weak or neutral workloads
Document where the speedup is small, unstable, or not worth claiming.

## Correctness evidence
Include:
- max absolute error
- mean absolute error
- relative L2 error
- dtype used
- whether the run was causal or non-causal

## Profiler observations
Capture:
- whether memory traffic visibly decreased
- whether occupancy changed
- whether launch overhead became less important at larger sequence lengths
- whether a chosen tile size increased register pressure

## Safe resume policy
Do not write a numeric claim here until:
1. the same workload has been re-run at least twice on the same hardware
2. the benchmark CSV is saved
3. the profiler evidence is archived

```

## docs/input_pipeline_check.md

```
# Input Pipeline Check

The distributed benchmarks in this repo intentionally default to synthetic token generation on-device or with negligible host overhead.

## Why
The goal is to isolate DDP and NCCL behavior. If the dataloader becomes the bottleneck, the communication story becomes ambiguous.

## What to verify on a target machine
- GPU utilization stays healthy
- data generation time is negligible relative to step time
- no host-side stalls dominate the timeline
- turning on a more complex dataloader does not suddenly change the interpretation of the communication results

```

## docs/interview_notes.md

```
# Interview Notes

## 1. What is the project?
This repo has two systems tracks. The first optimizes transformer attention inference using a Triton fused kernel. The second optimizes multi-GPU training throughput using PyTorch DDP and NCCL-aware tuning.

## 2. Why did you pick Triton?
I wanted kernel-level control without immediately dropping into a full custom CUDA extension. Triton exposed the levers I cared about: tiling, warps, stages, masking, and fusion.

## 3. What did you optimize in attention?
The main idea was to reduce intermediate memory traffic and launch overhead by fusing the core attention steps into a single forward kernel, then tune block sizes for different workload buckets.

## 4. How did you keep the benchmark fair?
I fixed shapes, dtype, warmup count, iteration count, and hardware. I compared every optimized run against a saved baseline artifact and checked correctness before using any performance number.

## 5. What did you tune in distributed training?
I focused on communication/computation overlap in DDP, especially `bucket_cap_mb`, while keeping the model and workload fixed. I also used AMP and validated that any gain was not just a batch-size trick.

## 6. Why synthetic data?
Synthetic tokens let me isolate DDP and NCCL behavior without blaming the input pipeline for a communication bottleneck.

## 7. What is the hardest part of the project?
Not writing the code. The hardest part is ensuring the bottleneck diagnosis is correct and the measured speedup is actually attributable to the intended change.

## 8. What would you do next?
I would extend the inference path to KV-cache style decode workloads and add profiler-automated summaries. For training, I would compare more overlap strategies and inspect gradient bucket ordering more deeply.

## 9. What are the limitations?
The Triton path is forward-only and intentionally shape-constrained. The training path is single-node DDP only. The repo favors credibility and explainability over broad framework scope.

## 10. How do you defend the resume bullets?
Every claim is supposed to map back to a config file, a command line, a raw CSV, and a profiler artifact. If I cannot show the receipt, I do not use the number.

```

## docs/metrics.md

```
# Metrics and Formulas

## Inference metrics

### Tokens per second
For full-sequence attention benchmarking in this repo:

```text
tokens_per_sec = (batch_size * seq_len) / median_latency_seconds
```

This is a workload-normalized throughput metric for the attention operator. We keep `num_heads`, `head_dim`, `dtype`, and causal mode fixed when comparing runs.

### Mean latency
Arithmetic mean of timed iteration latencies after warmup.

### Median latency
50th percentile latency across timed iterations after warmup. This is the default denominator for throughput calculations because it is less sensitive to outliers than the mean.

### P95 latency
95th percentile latency across timed iterations after warmup.

### Correctness deltas
- `max_abs_error = max(abs(y_ref - y_opt))`
- `mean_abs_error = mean(abs(y_ref - y_opt))`
- `relative_l2 = ||y_ref - y_opt|| / max(||y_ref||, eps)`

## Distributed training metrics

### Step time
Elapsed wall-clock time for one optimization step, including forward, backward, optimizer step, and synchronization required for stable measurement.

### Samples per second
```text
samples_per_sec = effective_global_batch / mean_step_time_seconds
```

### Tokens per second
```text
tokens_per_sec = (effective_global_batch * seq_len) / mean_step_time_seconds
```

### Scaling efficiency
```text
scaling_efficiency = (throughput_n / throughput_1gpu) / n
```

### Communication share
When profiler evidence is available, estimate the share of time spent in communication collectives relative to the total step time. This is supplemental evidence, not the only basis for a claim.

## Measurement discipline
- Warmup iterations are never mixed into timed measurements.
- The same timing method is used across compared runs.
- CUDA measurements synchronize before reading timestamps.
- Summary artifacts are saved to CSV and JSON, not just stdout.

```

## docs/project_spec.md

```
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

```

## docs/release_checklist.md

```
# Release Checklist

## Hardening gates

- All direct-entry scripts run from repo root without requiring editable-install path magic.
- `pytest` passes in a CPU-only environment.
- `scripts/install_check.py` prints a clear environment summary and exits cleanly on CPU-only machines.
- `ddp_smoke_test` works with NCCL when CUDA is present and with Gloo when CUDA is absent.
- Distributed benchmark orchestration records failed or skipped runs explicitly instead of dropping them.
- Output directories are created automatically before CSV, JSON, or plot writes.
- Relative config and result paths resolve against the repository root.
- Benchmarks preserve baseline-vs-optimized separation and write artifact files instead of only console logs.
- README command order matches the actual entry points and expected runtime behavior.

## Reviewer notes

This repo intentionally keeps the Triton fused-attention path scoped to realistic forward-only interview-grade workloads. It does not overclaim generality, and it records unsupported or unavailable runtime paths clearly.

```

## docs/repo_structure.md

```
# Repository Structure

```text
ML_Systems_Optimization_Suite/
├── README.md
├── WORKBOOK_REQUIREMENTS_SUMMARY.md
├── pyproject.toml
├── requirements.txt
├── Makefile
├── .gitignore
├── configs/
├── docs/
├── mlsys_opt/
├── benchmarks/
├── profiling/
├── scripts/
├── cpp/
└── tests/
```

## Top-level files
- `README.md` – top-level project story, quickstart, commands, and limitations.
- `WORKBOOK_REQUIREMENTS_SUMMARY.md` – extracted source-of-truth requirements from the workbook.
- `pyproject.toml` – editable package install and pytest configuration.
- `requirements.txt` – direct Python dependency list.
- `Makefile` – convenient targets for checks, tests, benchmarks, plots, and optional C++ builds.

## Configs
- `configs/workloads.yaml` – inference workload matrix reused by the benchmark harness.
- `configs/kernel/final_kernel_config.yaml` – default kernel choices and candidate search space.
- `configs/distributed/*.yaml` – baseline and tuned training settings.

## Documentation
- `docs/project_spec.md` – engineering scope and acceptance criteria.
- `docs/metrics.md` – KPI definitions and formulas.
- `docs/baseline_rules.md` – fairness rules for comparisons.
- `docs/triton_notes.md` – compact execution-model notes for interview prep.
- `docs/*findings.md` – structured write-up targets for measured observations.
- `docs/interview_notes.md` – concise explanation bank for recruiting conversations.

## Python package
- `mlsys_opt/common/` – shared utilities for logging, seeds, environment checks, benchmarking, paths, and validation.
- `mlsys_opt/kernel_optimization/` – baseline attention path, Triton kernels, correctness validation, config sweeps, and inference benchmarking.
- `mlsys_opt/distributed_training/` – GPT-like model, synthetic data, DDP utilities, train scripts, and benchmark orchestration.

## Benchmark outputs
- `benchmarks/results/inference/` – raw benchmark tables for attention runs.
- `benchmarks/results/distributed/` – raw benchmark tables for training runs.
- `benchmarks/plots/inference/` – generated throughput and latency charts.
- `benchmarks/plots/distributed/` – generated throughput and scaling charts.

## Profiling
- `profiling/smoke/` – tool sanity-check artifacts.
- `profiling/inference/` – baseline vs Triton traces and notes.
- `profiling/distributed/` – DDP/NCCL timeline captures.

## Scripts
- `scripts/install_check.py` – environment verification.
- `scripts/make_plots.py` – plot builder over saved CSV outputs.
- `scripts/*.sh` – convenience launchers for local use.
- `scripts/build_repo_dump.py` – regenerates the full file-by-file markdown dump.

## C++ / CUDA
- `cpp/src/cuda_device_probe.cu` – device discovery helper.
- `cpp/src/nccl_allreduce_bench.cu` – optional NCCL all-reduce microbenchmark.
- `cpp/CMakeLists.txt` – optional build configuration.

## Tests
- `tests/` – unit tests, smoke tests, config validation tests, and GPU-skip correctness tests.

```

## docs/triton_notes.md

```
# Triton Notes for Interview Prep

## Core execution model
Triton programs are launched over a logical grid. Each program instance is identified by a `program_id`, and each program usually handles a block or tile of the workload.

## Why that matters
This lets you reason in tiles rather than single threads. The key performance levers become:

- tile size
- memory access pattern
- masking strategy
- warp count
- pipeline stage count

## Important concepts used in this repo
### Masks
Masks let the kernel safely handle edge tiles where the sequence length is not a multiple of the tile size.

### Coalesced access
If adjacent threads read adjacent memory addresses, bandwidth usage is usually better. Bad access patterns can erase theoretical gains from fusion.

### Kernel fusion
The fused-attention path reduces intermediate writes compared with the classic unfused sequence of operations.

### Register pressure vs occupancy
Large tiles can reduce loop overhead but may hurt occupancy or increase register use. That is why the repo includes a config-sweep path instead of assuming one universal winner.

## Why Triton was chosen
It gives a readable Python-first route to GPU kernel experimentation while still exposing low-level knobs that matter in real performance work.

```

## docs/troubleshooting.md

```
# Troubleshooting

## `ModuleNotFoundError: No module named mlsys_opt`

Run commands from the repository root. The `scripts/` entrypoints now bootstrap the repo path automatically, but module commands still assume you are at the repo root or have installed the package with `pip install -e .`.

## `CUDA is not available`

The Triton validation path and the full distributed benchmark path both require a CUDA-capable PyTorch install. Use `python scripts/install_check.py` first to confirm visibility. If you are only validating structure on a laptop or CI runner, use `pytest` and the `ddp_smoke_test` path.

## Triton import failures

The benchmark harness records Triton rows as skipped when Triton is unavailable. Install Triton only on the target Linux/CUDA environment where you actually intend to benchmark the fused-attention kernel.

## Distributed benchmark skipped rows

If the distributed CSV contains skipped rows, the machine likely has too few visible GPUs for the requested world size or no CUDA at all. Use `--gpu-counts auto` to avoid asking for GPU counts that the host cannot satisfy.

## DDP hangs or crashes

Run the smoke test first:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m mlsys_opt.distributed_training.ddp_smoke_test
```

If that fails, do not trust benchmark numbers yet. Fix process-launch or device-visibility issues first.

## Plot generation produced nothing

Plot generation only writes images when the expected CSV files exist and contain the relevant columns. Run the benchmark commands first, then re-run `python scripts/make_plots.py`.

```

## mlsys_opt/__init__.py

```
__all__ = ["common", "kernel_optimization", "distributed_training"]

```

## mlsys_opt/common/__init__.py

```
from .paths import REPO_ROOT

```

## mlsys_opt/common/benchmarking.py

```
from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import torch


@dataclass
class BenchmarkStats:
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    iterations: int
    warmup: int
    tokens_per_sec: float | None = None
    peak_memory_bytes: int | None = None

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def benchmark_callable(
    fn: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
    use_cuda_timing: bool,
    tokens_processed: int | None = None,
    capture_memory: bool = False,
) -> BenchmarkStats:
    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0.")

    for _ in range(warmup):
        fn()
    if use_cuda_timing:
        torch.cuda.synchronize()
        if capture_memory:
            torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    for _ in range(iterations):
        if use_cuda_timing:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            latencies_ms.append(float(start.elapsed_time(end)))
        else:
            start = time.perf_counter()
            fn()
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    median_ms = statistics.median(latencies_ms)
    tokens_per_sec = None
    if tokens_processed is not None and median_ms > 0:
        tokens_per_sec = float(tokens_processed / (median_ms / 1000.0))

    peak_memory_bytes = torch.cuda.max_memory_allocated() if use_cuda_timing and capture_memory else None
    return BenchmarkStats(
        mean_ms=float(statistics.mean(latencies_ms)),
        median_ms=float(median_ms),
        p95_ms=float(percentile(latencies_ms, 0.95)),
        min_ms=float(min(latencies_ms)),
        max_ms=float(max(latencies_ms)),
        std_ms=float(statistics.pstdev(latencies_ms)),
        iterations=iterations,
        warmup=warmup,
        tokens_per_sec=tokens_per_sec,
        peak_memory_bytes=peak_memory_bytes,
    )

```

## mlsys_opt/common/env.py

```
from __future__ import annotations

import importlib.util
import platform
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class DeviceInfo:
    platform: str
    python_version: str
    torch_version: str
    cuda_available: bool
    cuda_device_count: int
    device_name: Optional[str]
    torch_cuda_version: Optional[str]
    triton_available: bool


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def get_device_info() -> DeviceInfo:
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return DeviceInfo(
        platform=platform.platform(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        device_name=device_name,
        torch_cuda_version=torch.version.cuda,
        triton_available=triton_available(),
    )


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this operation, but torch.cuda.is_available() returned False.")


def require_triton() -> None:
    if not triton_available():
        raise RuntimeError(
            "Triton is required for this operation but is not importable in the current environment."
        )


def validate_min_gpu_count(required: int) -> None:
    require_cuda()
    count = torch.cuda.device_count()
    if count < required:
        raise RuntimeError(
            f"Operation requires at least {required} CUDA device(s), but only {count} visible device(s) were found."
        )

```

## mlsys_opt/common/io.py

```
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def write_json(path: Path, payload: Mapping) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')


def _fieldnames_from_rows(rows: Sequence[Mapping[str, object]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    return fieldnames


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        raise ValueError(f'Refusing to write empty CSV to {path}')
    fieldnames = _fieldnames_from_rows(rows)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    ensure_dir(path.parent)
    if not path.exists():
        write_csv(path, rows)
        return
    existing_rows = list(csv.DictReader(path.open('r', newline='', encoding='utf-8')))
    merged_rows: list[Mapping[str, object]] = [*existing_rows, *rows]
    write_csv(path, merged_rows)

```

## mlsys_opt/common/logging_utils.py

```
from __future__ import annotations

import logging
import sys
from typing import Optional


def get_logger(name: str, rank: Optional[int] = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name if rank is None else f"{name}.rank{rank}")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    prefix = f"[rank={rank}] " if rank is not None else ""
    handler.setFormatter(logging.Formatter(f"%(asctime)s | %(levelname)s | {prefix}%(name)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger

```

## mlsys_opt/common/paths.py

```
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / 'configs'
DOCS_DIR = REPO_ROOT / 'docs'
BENCHMARKS_DIR = REPO_ROOT / 'benchmarks'
BENCHMARK_RESULTS_DIR = BENCHMARKS_DIR / 'results'
BENCHMARK_PLOTS_DIR = BENCHMARKS_DIR / 'plots'
PROFILING_DIR = REPO_ROOT / 'profiling'


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path

```

## mlsys_opt/common/seed.py

```
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)

```

## mlsys_opt/common/validation.py

```
from __future__ import annotations

from typing import Iterable

import torch

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def parse_dtype(dtype: str) -> torch.dtype:
    normalized = dtype.lower()
    if normalized not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype}'. Supported values: {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[normalized]


def dtype_name(dtype: torch.dtype) -> str:
    for name, value in DTYPE_MAP.items():
        if value == dtype:
            return name
    return str(dtype)


def tolerance_for_dtype(dtype: str) -> tuple[float, float]:
    normalized = dtype.lower()
    if normalized == "fp16":
        return 5e-2, 5e-2
    if normalized == "bf16":
        return 8e-2, 8e-2
    if normalized == "fp32":
        return 1e-4, 1e-4
    raise ValueError(f"Unsupported dtype for tolerance lookup: {dtype}")


def validate_attention_dimensions(
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
) -> None:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if num_heads <= 0:
        raise ValueError("num_heads must be positive.")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")
    if head_dim <= 0:
        raise ValueError("head_dim must be positive.")
    if head_dim not in (16, 32, 64, 128):
        raise ValueError(
            "Supported head dimensions are 16, 32, 64, and 128. "
            "This repository targets 64 and 128 for benchmarked runs."
        )


def validate_qkv_tensors(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"Q, K, and V must have identical shapes. Got {q.shape}, {k.shape}, and {v.shape}.")
    if q.ndim != 4:
        raise ValueError(f"Expected tensors shaped [batch, heads, seq, head_dim], got ndim={q.ndim}.")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q, K, and V must be on the same device.")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q, K, and V must have the same dtype.")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("Q, K, and V must be contiguous for the Triton fused-attention path.")


def validate_positive_ints(values: Iterable[tuple[str, int]]) -> None:
    for name, value in values:
        if value <= 0:
            raise ValueError(f"{name} must be positive; got {value}.")

```

## mlsys_opt/distributed_training/__init__.py

```
from .models.gpt_like import GPTLikeLM

```

## mlsys_opt/distributed_training/benchmark_distributed.py

```
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from mlsys_opt.common.io import ensure_dir, write_csv
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import resolve_repo_path


def _summary_path(config_path: Path, gpu_count: int) -> Path:
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    run_name = payload['run']['run_name']
    output_dir = resolve_repo_path(payload['run']['summary_output_dir'])
    return output_dir / f'{run_name}_{gpu_count}gpu_summary.json'


def parse_gpu_counts(raw: str, visible_gpus: int) -> list[int]:
    if raw.strip().lower() == 'auto':
        candidates = [1, 2, 4]
        if visible_gpus <= 0:
            return []
        return [count for count in candidates if count <= visible_gpus]
    parsed = sorted({int(item.strip()) for item in raw.split(',') if item.strip()})
    if any(item <= 0 for item in parsed):
        raise ValueError('All gpu-count values must be positive integers.')
    return parsed


def run_subprocess(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _launcher_prefix(binary_override: str | None) -> list[str]:
    if binary_override:
        return [binary_override]
    return [sys.executable, '-m', 'torch.distributed.run']


def _failure_row(*, label: str, gpu_count: int, error: str, status: str = 'failed') -> dict[str, Any]:
    return {
        'label': label,
        'mode_label': label,
        'requested_gpu_count': gpu_count,
        'world_size': gpu_count,
        'status': status,
        'error': error,
        'rank': 0,
        'device': '',
        'backend': '',
        'steps': '',
        'warmup_steps': '',
        'grad_accum_steps': '',
        'mean_step_time_ms': '',
        'median_step_time_ms': '',
        'p95_step_time_ms': '',
        'samples_per_sec': '',
        'tokens_per_sec': '',
        'final_loss': '',
        'bucket_cap_mb': '',
        'gradient_as_bucket_view': '',
        'static_graph': '',
        'amp_dtype': '',
        'micro_batch_size': '',
        'seq_len': '',
        'vocab_size': '',
        'model_embed_dim': '',
        'model_layers': '',
        'scaling_efficiency': '',
        'run_name': '',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Orchestrate baseline and tuned DDP benchmark runs.')
    parser.add_argument('--baseline-config', type=Path, required=True)
    parser.add_argument('--tuned-config', type=Path, required=True)
    parser.add_argument('--gpu-counts', type=str, default='auto')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--torchrun-bin', type=str, default=None, help='Optional override for the torchrun binary.')
    parser.add_argument('--strict', action='store_true', help='Exit on the first failed distributed run.')
    args = parser.parse_args()

    logger = get_logger('benchmark_distributed')
    output_path = resolve_repo_path(args.output)
    ensure_dir(output_path.parent)

    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_counts = parse_gpu_counts(args.gpu_counts, visible_gpus)
    requested_counts = gpu_counts if args.gpu_counts.strip().lower() == 'auto' else parse_gpu_counts(args.gpu_counts, visible_gpus)

    summaries: list[dict[str, Any]] = []
    if visible_gpus <= 0:
        error = (
            'CUDA is not available. Distributed benchmark configs in this repo target NCCL on one or more GPUs. '
            'Use torchrun ... ddp_smoke_test for a CPU/Gloo connectivity check instead.'
        )
        logger.warning(error)
        for label in ['baseline', 'tuned']:
            for gpu_count in requested_counts or [1]:
                summaries.append(_failure_row(label=label, gpu_count=gpu_count, error=error, status='skipped'))
        write_csv(output_path, summaries)
        logger.info('Wrote distributed benchmark summary with skipped rows to %s', output_path)
        return

    launcher_prefix = _launcher_prefix(args.torchrun_bin)
    gpu_counts_to_run = gpu_counts

    for config_path, label in [(args.baseline_config, 'baseline'), (args.tuned_config, 'tuned')]:
        config_path = resolve_repo_path(config_path)
        for gpu_count in requested_counts:
            if gpu_count > visible_gpus:
                message = f'Requested gpu_count={gpu_count}, but only {visible_gpus} visible CUDA device(s) were detected.'
                logger.warning(message)
                summaries.append(_failure_row(label=label, gpu_count=gpu_count, error=message, status='skipped'))
                continue

            if gpu_count not in gpu_counts_to_run:
                continue

            command = [
                *launcher_prefix,
                '--standalone',
                f'--nproc-per-node={gpu_count}',
                '-m',
                f'mlsys_opt.distributed_training.train_{label}',
                '--config',
                str(config_path),
            ]
            logger.info('Launching %s', ' '.join(command))
            try:
                run_subprocess(command)
                summary_path = _summary_path(config_path, gpu_count)
                if not summary_path.exists():
                    raise FileNotFoundError(
                        f'Expected summary file {summary_path} was not produced by the training script.'
                    )
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                summary['label'] = label
                summary['requested_gpu_count'] = gpu_count
                summaries.append(summary)
            except Exception as exc:
                logger.exception('Distributed run failed for label=%s gpu_count=%d', label, gpu_count)
                summaries.append(_failure_row(label=label, gpu_count=gpu_count, error=str(exc), status='failed'))
                if args.strict:
                    write_csv(output_path, summaries)
                    raise

    ok_rows = [row for row in summaries if row.get('status') == 'ok']
    one_gpu_baseline = next((row for row in ok_rows if row.get('label') == 'baseline' and row.get('world_size') == 1), None)
    baseline_throughput = float(one_gpu_baseline['samples_per_sec']) if one_gpu_baseline else None

    for row in summaries:
        if baseline_throughput is not None and row.get('status') == 'ok':
            row['scaling_efficiency'] = float(row['samples_per_sec']) / baseline_throughput / float(row['world_size'])
        else:
            row['scaling_efficiency'] = row.get('scaling_efficiency', '')

    write_csv(output_path, summaries)
    logger.info('Wrote aggregated distributed results to %s', output_path)


if __name__ == '__main__':
    main()

```

## mlsys_opt/distributed_training/ddp_smoke_test.py

```
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.distributed_training.ddp_utils import all_reduce_mean, cleanup_distributed, setup_distributed


def main() -> None:
    ctx = setup_distributed(backend='nccl' if torch.cuda.is_available() else 'gloo')
    logger = get_logger('ddp_smoke_test', rank=ctx.rank)

    try:
        model = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 16)).to(ctx.device)
        if ctx.is_distributed:
            model = DDP(model, device_ids=[ctx.local_rank] if ctx.device.type == 'cuda' else None)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(8, 32, device=ctx.device)
        loss = model(x).pow(2).mean()
        loss.backward()
        optimizer.step()

        reduced_loss = all_reduce_mean(loss.detach().float()).item()
        logger.info(
            'DDP smoke test completed successfully on device=%s world_size=%d reduced_loss=%.6f',
            ctx.device,
            ctx.world_size,
            reduced_loss,
        )
    finally:
        cleanup_distributed()


if __name__ == '__main__':
    main()

```

## mlsys_opt/distributed_training/ddp_utils.py

```
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_distributed: bool
    backend: str


def setup_distributed(backend: str = 'nccl') -> DistributedContext:
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_distributed = world_size > 1

    if is_distributed:
        if backend == 'nccl':
            if not torch.cuda.is_available():
                raise RuntimeError('NCCL backend requires CUDA, but CUDA is not available.')
            if torch.cuda.device_count() <= local_rank:
                raise RuntimeError(
                    f'LOCAL_RANK={local_rank} is invalid because only {torch.cuda.device_count()} CUDA device(s) are visible.'
                )
            torch.cuda.set_device(local_rank)
            device = torch.device('cuda', local_rank)
        elif backend == 'gloo':
            if torch.cuda.is_available() and torch.cuda.device_count() > local_rank:
                torch.cuda.set_device(local_rank)
                device = torch.device('cuda', local_rank)
            else:
                device = torch.device('cpu')
        else:
            raise ValueError(f'Unsupported distributed backend: {backend}')

        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                timeout=timedelta(minutes=30),
            )
    else:
        if torch.cuda.is_available():
            device = torch.device('cuda', 0)
            torch.cuda.set_device(device)
        else:
            device = torch.device('cpu')

    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_distributed=is_distributed,
        backend=backend,
    )


def barrier_if_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    reduced = value.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced

```

## mlsys_opt/distributed_training/models/__init__.py

```
from .gpt_like import GPTLikeLM

```

## mlsys_opt/distributed_training/models/gpt_like.py

```
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GPTLikeConfig:
    vocab_size: int
    seq_len: int
    embed_dim: int
    num_heads: int
    num_layers: int
    mlp_ratio: float = 4.0
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}.")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTLikeConfig) -> None:
        super().__init__()
        hidden_dim = int(cfg.embed_dim * cfg.mlp_ratio)
        self.ln_1 = nn.LayerNorm(cfg.embed_dim)
        self.attn = CausalSelfAttention(cfg.embed_dim, cfg.num_heads, cfg.dropout)
        self.ln_2 = nn.LayerNorm(cfg.embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, cfg.embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPTLikeLM(nn.Module):
    def __init__(self, cfg: GPTLikeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.ln_f = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.cfg.seq_len:
            raise ValueError(f"Input seq_len={seq_len} exceeds configured model seq_len={self.cfg.seq_len}.")
        positions = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        x = self.tok_emb(input_ids) + self.pos_emb(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

```

## mlsys_opt/distributed_training/synthetic_data.py

```
from __future__ import annotations

import torch


def synthetic_language_batch(
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    seed: int,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + step)
    tokens = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len + 1),
        generator=generator,
        dtype=torch.long,
    )
    input_ids = tokens[:, :-1].to(device, non_blocking=True)
    targets = tokens[:, 1:].to(device, non_blocking=True)
    return input_ids, targets

```

## mlsys_opt/distributed_training/train_baseline.py

```
from __future__ import annotations

from mlsys_opt.distributed_training.train_common import build_parser, run_training


def main() -> None:
    args = build_parser().parse_args()
    run_training(args.config, tuned=False)


if __name__ == "__main__":
    main()

```

## mlsys_opt/distributed_training/train_common.py

```
from __future__ import annotations

import argparse
import contextlib
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from mlsys_opt.common.io import ensure_dir, write_json
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import resolve_repo_path
from mlsys_opt.common.seed import set_seed
from mlsys_opt.common.validation import validate_positive_ints
from mlsys_opt.distributed_training.ddp_utils import (
    all_reduce_mean,
    barrier_if_distributed,
    cleanup_distributed,
    setup_distributed,
)
from mlsys_opt.distributed_training.models.gpt_like import GPTLikeConfig, GPTLikeLM
from mlsys_opt.distributed_training.synthetic_data import synthetic_language_batch


@dataclass
class TrainSummary:
    run_name: str
    mode_label: str
    status: str
    error: str
    world_size: int
    rank: int
    device: str
    backend: str
    steps: int
    warmup_steps: int
    grad_accum_steps: int
    mean_step_time_ms: float
    median_step_time_ms: float
    p95_step_time_ms: float
    samples_per_sec: float
    tokens_per_sec: float
    final_loss: float
    bucket_cap_mb: float | None
    gradient_as_bucket_view: bool
    static_graph: bool
    amp_dtype: str
    micro_batch_size: int
    seq_len: int
    vocab_size: int
    model_embed_dim: int
    model_layers: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError('Cannot compute percentile of empty values.')
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    w = pos - lo
    return values[lo] * (1 - w) + values[hi] * w


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'Expected a mapping in config file {path}, got {type(payload).__name__}.')
    return payload


def validate_training_config(cfg: dict[str, Any]) -> None:
    for top_key in ['run', 'model', 'optimizer', 'data']:
        if top_key not in cfg:
            raise KeyError(f'Missing top-level config section: {top_key}')

    run_cfg = cfg['run']
    ddp_cfg = run_cfg['ddp']
    model_cfg = cfg['model']
    data_cfg = cfg['data']
    optim_cfg = cfg['optimizer']

    validate_positive_ints([
        ('steps', int(run_cfg['steps'])),
        ('grad_accum_steps', int(run_cfg['grad_accum_steps'])),
        ('log_every', int(run_cfg['log_every'])),
        ('micro_batch_size', int(data_cfg['micro_batch_size'])),
        ('vocab_size', int(model_cfg['vocab_size'])),
        ('seq_len', int(model_cfg['seq_len'])),
        ('embed_dim', int(model_cfg['embed_dim'])),
        ('num_heads', int(model_cfg['num_heads'])),
        ('num_layers', int(model_cfg['num_layers'])),
    ])

    if int(run_cfg['warmup_steps']) < 0:
        raise ValueError('warmup_steps must be >= 0.')
    if int(run_cfg['warmup_steps']) >= int(run_cfg['steps']):
        raise ValueError('warmup_steps must be strictly smaller than steps.')
    if str(run_cfg['amp_dtype']).lower() not in {'fp16', 'bf16', 'fp32', 'none'}:
        raise ValueError("amp_dtype must be one of {'fp16', 'bf16', 'fp32', 'none'}.")
    if str(ddp_cfg['backend']).lower() not in {'nccl', 'gloo'}:
        raise ValueError("ddp.backend must be 'nccl' or 'gloo'.")
    if ddp_cfg['bucket_cap_mb'] is not None and float(ddp_cfg['bucket_cap_mb']) <= 0:
        raise ValueError('bucket_cap_mb must be > 0 when provided.')
    if float(optim_cfg['lr']) <= 0:
        raise ValueError('optimizer.lr must be > 0.')

    GPTLikeConfig(**model_cfg)


def autocast_context(device: torch.device, amp_dtype: str):
    if device.type != 'cuda':
        return contextlib.nullcontext()
    if amp_dtype == 'fp16':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    if amp_dtype == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _ddp_kwargs(ddp_cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'gradient_as_bucket_view': bool(ddp_cfg['gradient_as_bucket_view']),
        'static_graph': bool(ddp_cfg['static_graph']),
        'find_unused_parameters': bool(ddp_cfg['find_unused_parameters']),
    }
    if ddp_cfg['bucket_cap_mb'] is not None:
        kwargs['bucket_cap_mb'] = float(ddp_cfg['bucket_cap_mb'])
    return kwargs


def run_training(config_path: Path, *, tuned: bool) -> TrainSummary:
    config_path = resolve_repo_path(config_path)
    cfg = load_config(config_path)
    validate_training_config(cfg)

    run_cfg = cfg['run']
    ddp_cfg = run_cfg['ddp']
    model_cfg = GPTLikeConfig(**cfg['model'])
    data_cfg = cfg['data']
    optim_cfg = cfg['optimizer']
    mode_label = 'tuned' if tuned else 'baseline'

    ctx = None
    try:
        ctx = setup_distributed(backend=str(ddp_cfg['backend']).lower())
        logger = get_logger('train', rank=ctx.rank)
        set_seed(int(run_cfg['seed']) + ctx.rank)

        model = GPTLikeLM(model_cfg).to(ctx.device)
        if ctx.is_distributed:
            model = DDP(
                model,
                device_ids=[ctx.local_rank] if ctx.device.type == 'cuda' else None,
                **_ddp_kwargs(ddp_cfg),
            )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(optim_cfg['lr']),
            betas=tuple(optim_cfg['betas']),
            weight_decay=float(optim_cfg['weight_decay']),
        )

        requested_amp_dtype = str(run_cfg['amp_dtype']).lower()
        if requested_amp_dtype == 'none':
            amp_dtype = 'fp32'
        elif ctx.device.type != 'cuda' and requested_amp_dtype == 'fp16':
            amp_dtype = 'fp32'
        else:
            amp_dtype = requested_amp_dtype

        use_scaler = ctx.device.type == 'cuda' and amp_dtype == 'fp16'
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
        micro_batch_size = int(data_cfg['micro_batch_size'])
        steps = int(run_cfg['steps'])
        warmup_steps = int(run_cfg['warmup_steps'])
        grad_accum_steps = int(run_cfg['grad_accum_steps'])
        log_every = int(run_cfg['log_every'])
        detect_anomaly = bool(run_cfg.get('detect_anomaly', False))

        step_times_ms: list[float] = []
        final_loss_value = 0.0

        anomaly_context = torch.autograd.detect_anomaly() if detect_anomaly else contextlib.nullcontext()
        with anomaly_context:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                if ctx.device.type == 'cuda':
                    torch.cuda.synchronize()

                step_start = time.perf_counter()
                loss_value = None

                for micro_step in range(grad_accum_steps):
                    input_ids, targets = synthetic_language_batch(
                        batch_size=micro_batch_size,
                        seq_len=model_cfg.seq_len,
                        vocab_size=model_cfg.vocab_size,
                        device=ctx.device,
                        seed=int(run_cfg['seed']) + ctx.rank * 1000,
                        step=step * grad_accum_steps + micro_step,
                    )
                    with autocast_context(ctx.device, amp_dtype):
                        logits = model(input_ids)
                        loss = F.cross_entropy(
                            logits.reshape(-1, model_cfg.vocab_size),
                            targets.reshape(-1),
                        ) / grad_accum_steps

                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    loss_value = loss.detach()

                if float(optim_cfg['grad_clip_norm']) > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(optim_cfg['grad_clip_norm']))

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                if ctx.device.type == 'cuda':
                    torch.cuda.synchronize()
                step_end = time.perf_counter()
                step_ms = (step_end - step_start) * 1000.0

                if loss_value is None:
                    raise RuntimeError('Loss was never computed in the training loop.')
                mean_loss = all_reduce_mean(loss_value.float()).item()
                final_loss_value = mean_loss

                if step >= warmup_steps:
                    step_times_ms.append(step_ms)

                if ctx.rank == 0 and ((step + 1) % log_every == 0 or step == steps - 1):
                    logger.info(
                        'mode=%s step=%d/%d loss=%.4f step_ms=%.3f device=%s world_size=%d',
                        mode_label,
                        step + 1,
                        steps,
                        mean_loss,
                        step_ms,
                        ctx.device,
                        ctx.world_size,
                    )

        if not step_times_ms:
            raise RuntimeError('No timed steps were collected. Increase steps or reduce warmup_steps.')

        mean_step_ms = sum(step_times_ms) / len(step_times_ms)
        median_step_ms = statistics.median(step_times_ms)
        p95_step_ms = _percentile(step_times_ms, 0.95)
        effective_global_batch = micro_batch_size * ctx.world_size * grad_accum_steps
        samples_per_sec = effective_global_batch / (mean_step_ms / 1000.0)
        tokens_per_sec = (effective_global_batch * model_cfg.seq_len) / (mean_step_ms / 1000.0)

        summary = TrainSummary(
            run_name=str(run_cfg['run_name']),
            mode_label=mode_label,
            status='ok',
            error='',
            world_size=ctx.world_size,
            rank=ctx.rank,
            device=str(ctx.device),
            backend=str(ddp_cfg['backend']).lower(),
            steps=steps,
            warmup_steps=warmup_steps,
            grad_accum_steps=grad_accum_steps,
            mean_step_time_ms=mean_step_ms,
            median_step_time_ms=median_step_ms,
            p95_step_time_ms=p95_step_ms,
            samples_per_sec=samples_per_sec,
            tokens_per_sec=tokens_per_sec,
            final_loss=final_loss_value,
            bucket_cap_mb=ddp_cfg['bucket_cap_mb'],
            gradient_as_bucket_view=bool(ddp_cfg['gradient_as_bucket_view']),
            static_graph=bool(ddp_cfg['static_graph']),
            amp_dtype=amp_dtype,
            micro_batch_size=micro_batch_size,
            seq_len=model_cfg.seq_len,
            vocab_size=model_cfg.vocab_size,
            model_embed_dim=model_cfg.embed_dim,
            model_layers=model_cfg.num_layers,
        )

        barrier_if_distributed()
        if ctx.rank == 0:
            output_dir = ensure_dir(resolve_repo_path(run_cfg['summary_output_dir']))
            summary_path = output_dir / f"{run_cfg['run_name']}_{ctx.world_size}gpu_summary.json"
            write_json(summary_path, summary.to_dict())
            logger.info('Wrote summary to %s', summary_path)

        return summary
    finally:
        if ctx is not None:
            cleanup_distributed()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run GPT-like training benchmark.')
    parser.add_argument('--config', type=Path, required=True)
    return parser

```

## mlsys_opt/distributed_training/train_tuned.py

```
from __future__ import annotations

from mlsys_opt.distributed_training.train_common import build_parser, run_training


def main() -> None:
    args = build_parser().parse_args()
    run_training(args.config, tuned=True)


if __name__ == "__main__":
    main()

```

## mlsys_opt/kernel_optimization/__init__.py

```
from .baselines.baseline_attention import manual_attention

```

## mlsys_opt/kernel_optimization/baselines/__init__.py

```
from .baseline_attention import build_attention_tensors, manual_attention

```

## mlsys_opt/kernel_optimization/baselines/baseline_attention.py

```
from __future__ import annotations

import math

import torch

from mlsys_opt.common.validation import parse_dtype, validate_attention_dimensions, validate_qkv_tensors


def build_attention_tensors(
    *,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: str,
    device: torch.device | str,
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    validate_attention_dimensions(batch_size, num_heads, seq_len, head_dim)
    torch_dtype = parse_dtype(dtype)
    generator = torch.Generator(device=device if str(device).startswith('cuda') else 'cpu')
    generator.manual_seed(seed)
    shape = (batch_size, num_heads, seq_len, head_dim)
    q = torch.randn(shape, device=device, dtype=torch_dtype, generator=generator).contiguous()
    k = torch.randn(shape, device=device, dtype=torch_dtype, generator=generator).contiguous()
    v = torch.randn(shape, device=device, dtype=torch_dtype, generator=generator).contiguous()
    return q, k, v


def manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    scale: float | None = None,
) -> torch.Tensor:
    validate_qkv_tensors(q, k, v)
    _, _, seq_len, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    scores = torch.matmul(q.float(), k.transpose(-2, -1).float()) * scale
    if is_causal:
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float('-inf'))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v.float())
    return out.to(q.dtype).contiguous()

```

## mlsys_opt/kernel_optimization/benchmark_attention.py

```
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from mlsys_opt.common.benchmarking import benchmark_callable
from mlsys_opt.common.env import require_cuda, triton_available
from mlsys_opt.common.io import ensure_dir, write_csv, utc_timestamp
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import CONFIGS_DIR, resolve_repo_path
from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors, manual_attention
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import triton_fused_attention
from mlsys_opt.kernel_optimization.validate_attention import validate_attention


def load_workloads(config_path: Path, include_stretch: bool = True) -> list[dict[str, Any]]:
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    workloads: list[dict[str, Any]] = []
    for group_name, group_items in payload['workloads'].items():
        if group_name == 'stretch' and not include_stretch:
            continue
        for item in group_items:
            workloads.append({'group': group_name, **item})
    return workloads


def _run_impl(
    *,
    impl_name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    fn = (
        (lambda: manual_attention(q, k, v, is_causal=causal))
        if impl_name == 'baseline'
        else (lambda: triton_fused_attention(q, k, v, is_causal=causal))
    )
    stats = benchmark_callable(
        fn,
        warmup=warmup,
        iterations=iterations,
        use_cuda_timing=True,
        tokens_processed=q.shape[0] * q.shape[2],
        capture_memory=True,
    )
    row: dict[str, Any] = {
        'timestamp_utc': utc_timestamp(),
        'implementation': impl_name,
        **stats.to_dict(),
    }
    return row


def _error_row(workload_metadata: dict[str, Any], impl_name: str, bench_warmup: int, bench_iters: int, error: str) -> dict[str, Any]:
    return {
        **workload_metadata,
        'timestamp_utc': utc_timestamp(),
        'implementation': impl_name,
        'mean_ms': '',
        'median_ms': '',
        'p95_ms': '',
        'min_ms': '',
        'max_ms': '',
        'std_ms': '',
        'iterations': bench_iters,
        'warmup': bench_warmup,
        'tokens_per_sec': '',
        'peak_memory_bytes': '',
        'status': 'failed',
        'error': error,
        'max_abs_error': '',
        'mean_abs_error': '',
        'relative_l2_error': '',
    }


def benchmark_workloads(
    *,
    config_path: Path,
    output: Path,
    mode: str,
    include_stretch: bool,
    warmup: int | None,
    iterations: int | None,
) -> list[dict[str, Any]]:
    require_cuda()
    config_path = resolve_repo_path(config_path)
    output = resolve_repo_path(output)
    logger = get_logger('benchmark_attention')
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    default_warmup = int(payload['metadata']['default_warmup'])
    default_iterations = int(payload['metadata']['default_iterations'])
    workloads = load_workloads(config_path, include_stretch=include_stretch)
    rows: list[dict[str, Any]] = []

    for workload in workloads:
        logger.info('Benchmarking workload=%s', workload['name'])
        bench_warmup = warmup if warmup is not None else default_warmup
        bench_iters = iterations if iterations is not None else default_iterations
        workload_metadata = {
            'group': workload['group'],
            'workload_name': workload['name'],
            'batch_size': workload['batch_size'],
            'num_heads': workload['num_heads'],
            'seq_len': workload['seq_len'],
            'head_dim': workload['head_dim'],
            'dtype': workload['dtype'],
            'causal': workload['causal'],
        }
        try:
            q, k, v = build_attention_tensors(
                batch_size=int(workload['batch_size']),
                num_heads=int(workload['num_heads']),
                seq_len=int(workload['seq_len']),
                head_dim=int(workload['head_dim']),
                dtype=str(workload['dtype']),
                device='cuda',
                seed=17,
            )
        except Exception as exc:
            rows.append(_error_row(workload_metadata, 'baseline', bench_warmup, bench_iters, str(exc)))
            if mode in {'triton', 'compare'}:
                rows.append(_error_row(workload_metadata, 'triton', bench_warmup, bench_iters, str(exc)))
            continue

        try:
            baseline_row = _run_impl(
                impl_name='baseline',
                q=q,
                k=k,
                v=v,
                causal=bool(workload['causal']),
                warmup=bench_warmup,
                iterations=bench_iters,
            )
            rows.append(
                {
                    **workload_metadata,
                    **baseline_row,
                    'status': 'ok',
                    'error': '',
                    'max_abs_error': '',
                    'mean_abs_error': '',
                    'relative_l2_error': '',
                }
            )
        except Exception as exc:
            rows.append(_error_row(workload_metadata, 'baseline', bench_warmup, bench_iters, str(exc)))
            if mode == 'baseline':
                continue

        if mode in {'triton', 'compare'}:
            if not triton_available():
                rows.append(
                    {
                        **workload_metadata,
                        'timestamp_utc': utc_timestamp(),
                        'implementation': 'triton',
                        'mean_ms': '',
                        'median_ms': '',
                        'p95_ms': '',
                        'min_ms': '',
                        'max_ms': '',
                        'std_ms': '',
                        'iterations': bench_iters,
                        'warmup': bench_warmup,
                        'tokens_per_sec': '',
                        'peak_memory_bytes': '',
                        'status': 'skipped',
                        'error': 'Triton unavailable',
                        'max_abs_error': '',
                        'mean_abs_error': '',
                        'relative_l2_error': '',
                    }
                )
                continue
            try:
                validation = validate_attention(
                    batch_size=int(workload['batch_size']),
                    num_heads=int(workload['num_heads']),
                    seq_len=int(workload['seq_len']),
                    head_dim=int(workload['head_dim']),
                    dtype=str(workload['dtype']),
                    causal=bool(workload['causal']),
                )
                triton_row = _run_impl(
                    impl_name='triton',
                    q=q,
                    k=k,
                    v=v,
                    causal=bool(workload['causal']),
                    warmup=bench_warmup,
                    iterations=bench_iters,
                )
                rows.append(
                    {
                        **workload_metadata,
                        **triton_row,
                        'status': 'ok' if validation.passed else 'validation_failed',
                        'error': '',
                        'max_abs_error': validation.max_abs_error,
                        'mean_abs_error': validation.mean_abs_error,
                        'relative_l2_error': validation.relative_l2_error,
                    }
                )
            except Exception as exc:
                rows.append(_error_row(workload_metadata, 'triton', bench_warmup, bench_iters, str(exc)))

    write_csv(output, rows)
    logger.info('Wrote %d benchmark row(s) to %s', len(rows), output)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Benchmark baseline and Triton fused-attention implementations.')
    parser.add_argument('--config', type=Path, default=CONFIGS_DIR / 'workloads.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['baseline', 'triton', 'compare'], default='compare')
    parser.add_argument('--smoke-only', action='store_true', help='Exclude stretch workloads.')
    parser.add_argument('--warmup', type=int, default=None)
    parser.add_argument('--iterations', type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_dir(resolve_repo_path(args.output).parent)
    benchmark_workloads(
        config_path=args.config,
        output=args.output,
        mode=args.mode,
        include_stretch=not args.smoke_only,
        warmup=args.warmup,
        iterations=args.iterations,
    )


if __name__ == '__main__':
    main()

```

## mlsys_opt/kernel_optimization/sweep_kernel_configs.py

```
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from mlsys_opt.common.benchmarking import benchmark_callable
from mlsys_opt.common.env import require_cuda, triton_available
from mlsys_opt.common.io import write_csv
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import KernelConfig, triton_fused_attention


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep Triton fused-attention kernel configs.")
    parser.add_argument("--profile", choices=["short", "long"], default="short")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "kernel" / "final_kernel_config.yaml")
    parser.add_argument("--workloads", type=Path, default=CONFIGS_DIR / "workloads.yaml")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=15)
    args = parser.parse_args()

    require_cuda()
    if not triton_available():
        raise RuntimeError("Triton is not importable; cannot sweep fused-attention configs.")

    logger = get_logger("sweep_kernel_configs")
    kernel_doc = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    workload_doc = yaml.safe_load(args.workloads.read_text(encoding="utf-8"))

    all_workloads = workload_doc["workloads"]["standard"] + workload_doc["workloads"]["stretch"]
    if args.profile == "short":
        selected = [w for w in all_workloads if int(w["seq_len"]) <= 512]
    else:
        selected = [w for w in all_workloads if int(w["seq_len"]) >= 1024]

    candidates = [
        KernelConfig(
            block_m=int(item["block_m"]),
            block_n=int(item["block_n"]),
            num_warps=int(item["num_warps"]),
            num_stages=int(item["num_stages"]),
        )
        for item in kernel_doc["defaults"]["candidate_configs"]
    ]

    rows: list[dict[str, Any]] = []
    for workload in selected:
        q, k, v = build_attention_tensors(
            batch_size=int(workload["batch_size"]),
            num_heads=int(workload["num_heads"]),
            seq_len=int(workload["seq_len"]),
            head_dim=int(workload["head_dim"]),
            dtype=str(workload["dtype"]),
            device="cuda",
            seed=17,
        )
        for candidate in candidates:
            logger.info("Sweeping workload=%s config=%s", workload["name"], candidate)
            stats = benchmark_callable(
                lambda: triton_fused_attention(q, k, v, is_causal=bool(workload["causal"]), config=candidate),
                warmup=args.warmup,
                iterations=args.iterations,
                use_cuda_timing=True,
                tokens_processed=q.shape[0] * q.shape[2],
                capture_memory=False,
            )
            rows.append(
                {
                    "workload_name": workload["name"],
                    "seq_len": workload["seq_len"],
                    "batch_size": workload["batch_size"],
                    "num_heads": workload["num_heads"],
                    "head_dim": workload["head_dim"],
                    "dtype": workload["dtype"],
                    "causal": workload["causal"],
                    **candidate.to_dict(),
                    **stats.to_dict(),
                }
            )

    write_csv(args.output, rows)
    logger.info("Wrote %d sweep row(s) to %s", len(rows), args.output)


if __name__ == "__main__":
    main()

```

## mlsys_opt/kernel_optimization/triton_kernels/__init__.py

```
from .availability import HAS_TRITON

```

## mlsys_opt/kernel_optimization/triton_kernels/availability.py

```
from __future__ import annotations

import importlib.util

HAS_TRITON = importlib.util.find_spec("triton") is not None

```

## mlsys_opt/kernel_optimization/triton_kernels/fused_attention.py

```
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import yaml

from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.common.validation import validate_qkv_tensors
from .availability import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl


    @triton.jit
    def _fused_attention_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qk,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kk,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vk,
        stride_ob,
        stride_oh,
        stride_om,
        stride_ok,
        batch_size,
        num_heads,
        seq_len,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_bh = tl.program_id(axis=1)

        batch_id = pid_bh // num_heads
        head_id = pid_bh % num_heads

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = (
            q_ptr
            + batch_id * stride_qb
            + head_id * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qk
        )
        q = tl.load(q_ptrs, mask=(offs_m[:, None] < seq_len), other=0.0)

        m_i = tl.full((BLOCK_M,), -float('inf'), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        for n_start in range(0, seq_len, BLOCK_N):
            k_ptrs = (
                k_ptr
                + batch_id * stride_kb
                + head_id * stride_kh
                + offs_d[:, None] * stride_kk
                + (n_start + offs_n)[None, :] * stride_kn
            )
            v_ptrs = (
                v_ptr
                + batch_id * stride_vb
                + head_id * stride_vh
                + (n_start + offs_n)[:, None] * stride_vn
                + offs_d[None, :] * stride_vk
            )

            k = tl.load(k_ptrs, mask=(n_start + offs_n)[None, :] < seq_len, other=0.0)
            v = tl.load(v_ptrs, mask=(n_start + offs_n)[:, None] < seq_len, other=0.0)

            qk = tl.dot(q, k) * sm_scale

            if IS_CAUSAL:
                causal_mask = offs_m[:, None] >= (n_start + offs_n[None, :])
                qk = tl.where(causal_mask, qk, -float('inf'))

            block_m = tl.max(qk, axis=1)
            m_ij = tl.maximum(m_i, block_m)
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = (
            o_ptr
            + batch_id * stride_ob
            + head_id * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_ok
        )
        tl.store(o_ptrs, acc.to(q.dtype), mask=(offs_m[:, None] < seq_len))


@dataclass(frozen=True)
class KernelConfig:
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _load_default_config() -> dict:
    path = CONFIGS_DIR / 'kernel' / 'final_kernel_config.yaml'
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def suggest_kernel_config(seq_len: int, head_dim: int, dtype: torch.dtype) -> KernelConfig:
    config_doc = _load_default_config()
    recommended = config_doc['defaults']['recommended']
    if seq_len >= 1024 and dtype == torch.bfloat16:
        selected = recommended['long_sequences_bf16']
    elif seq_len >= 1024:
        selected = recommended['long_sequences']
    else:
        selected = recommended['short_sequences']
    return KernelConfig(
        block_m=int(selected['block_m']),
        block_n=int(selected['block_n']),
        num_warps=int(selected['num_warps']),
        num_stages=int(selected['num_stages']),
    )


def validate_triton_attention_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    validate_qkv_tensors(q, k, v)
    if not q.is_cuda:
        raise RuntimeError('Triton fused attention requires CUDA tensors.')
    if not HAS_TRITON:
        raise RuntimeError('Triton is not installed; fused attention is unavailable.')
    head_dim = q.shape[-1]
    if head_dim not in (16, 32, 64, 128):
        raise ValueError(f'Unsupported head_dim={head_dim}. Supported values: 16, 32, 64, 128.')
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f'Unsupported dtype for Triton fused attention: {q.dtype}. Supported dtypes: fp16 and bf16.'
        )
    if q.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('The active CUDA device does not report bf16 support, but bf16 attention was requested.')
    config_doc = _load_default_config()
    max_seq_len = int(config_doc['defaults']['max_seq_len'])
    if q.shape[2] > max_seq_len:
        raise ValueError(
            f'seq_len={q.shape[2]} exceeds the configured maximum supported seq_len={max_seq_len} for this repo.'
        )


def triton_fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    config: KernelConfig | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    validate_triton_attention_inputs(q, k, v)
    batch_size, num_heads, seq_len, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    if config is None:
        config = suggest_kernel_config(seq_len=seq_len, head_dim=head_dim, dtype=q.dtype)

    out = torch.empty_like(q)
    grid = (triton.cdiv(seq_len, config.block_m), batch_size * num_heads)

    _fused_attention_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        batch_size,
        num_heads,
        seq_len,
        scale,
        HEAD_DIM=head_dim,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        IS_CAUSAL=1 if is_causal else 0,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return out


def describe_support() -> dict[str, object]:
    config_doc = _load_default_config()
    return {
        'triton_available': HAS_TRITON,
        'supported_head_dims': [16, 32, 64, 128],
        'supported_dtypes': ['fp16', 'bf16'],
        'max_seq_len': int(config_doc['defaults']['max_seq_len']),
        'notes': [
            'Forward-only fused attention kernel.',
            'Primary benchmark targets are head_dim 64 and 128.',
            'Q, K, and V must be contiguous and shaped [batch, heads, seq, head_dim].',
        ],
    }

```

## mlsys_opt/kernel_optimization/triton_kernels/fused_softmax.py

```
from __future__ import annotations

import torch

from .availability import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_softmax_kernel(
        input_ptr,
        output_ptr,
        stride_input_row,
        stride_output_row,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(axis=0)
        row_start = row_idx * stride_input_row
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        row = tl.load(input_ptr + row_start + offsets, mask=mask, other=-float("inf"))
        row = row - tl.max(row, axis=0)
        numerators = tl.exp(row)
        denominator = tl.sum(numerators, axis=0)
        output = numerators / denominator
        tl.store(output_ptr + row_idx * stride_output_row + offsets, output, mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; fused_softmax is unavailable.")
    if not x.is_cuda:
        raise RuntimeError("Triton fused_softmax requires CUDA tensors.")
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D tensor, got shape {tuple(x.shape)}.")
    n_rows, n_cols = x.shape
    block_size = 1
    while block_size < n_cols:
        block_size *= 2
    out = torch.empty_like(x)
    _fused_softmax_kernel[(n_rows,)](
        x,
        out,
        x.stride(0),
        out.stride(0),
        n_cols,
        BLOCK_SIZE=block_size,
    )
    return out

```

## mlsys_opt/kernel_optimization/triton_kernels/matmul.py

```
from __future__ import annotations

import torch

from .availability import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=2, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=3, num_warps=8),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_start + offs_k)[None, :] * stride_ak
            b_ptrs = b_ptr + (k_start + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & ((k_start + offs_k)[None, :] < K), other=0.0)
            b = tl.load(b_ptrs, mask=((k_start + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc += tl.dot(a, b)

        c = acc.to(tl.float16)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; triton_matmul is unavailable.")
    if not a.is_cuda or not b.is_cuda:
        raise RuntimeError("Triton matmul requires CUDA tensors.")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("triton_matmul expects rank-2 tensors.")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for matmul: {a.shape} and {b.shape}.")
    if a.dtype != b.dtype:
        raise ValueError("Input dtypes must match.")
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    _matmul_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )
    return c

```

## mlsys_opt/kernel_optimization/triton_kernels/vector_add.py

```
from __future__ import annotations

import torch

from .availability import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl


    @triton.jit
    def _vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, x + y, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    if x.shape != y.shape:
        raise ValueError(f"Vector add requires identical shapes, got {x.shape} and {y.shape}.")
    if x.dtype != y.dtype:
        raise ValueError("Vector add requires matching dtypes.")
    if x.device != y.device:
        raise ValueError("Vector add requires tensors on the same device.")
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; vector_add is unavailable.")
    if not x.is_cuda:
        raise RuntimeError("Triton vector_add requires CUDA tensors.")
    out = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _vector_add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=block_size)
    return out

```

## mlsys_opt/kernel_optimization/validate_attention.py

```
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

import torch

from mlsys_opt.common.env import require_cuda, triton_available
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.validation import dtype_name, parse_dtype, tolerance_for_dtype
from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors, manual_attention
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import triton_fused_attention


@dataclass
class ValidationResult:
    batch_size: int
    num_heads: int
    seq_len: int
    head_dim: int
    dtype: str
    causal: bool
    max_abs_error: float
    mean_abs_error: float
    relative_l2_error: float
    atol: float
    rtol: float
    passed: bool


def validate_attention(
    *,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: str,
    causal: bool,
    seed: int = 17,
) -> ValidationResult:
    require_cuda()
    if not triton_available():
        raise RuntimeError("Triton is not importable; cannot validate the Triton fused-attention path.")
    q, k, v = build_attention_tensors(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        dtype=dtype,
        device="cuda",
        seed=seed,
    )
    with torch.no_grad():
        reference = manual_attention(q, k, v, is_causal=causal)
        optimized = triton_fused_attention(q, k, v, is_causal=causal)

    diff = (reference - optimized).float()
    max_abs = float(diff.abs().max().item())
    mean_abs = float(diff.abs().mean().item())
    denom = torch.clamp(reference.float().norm(), min=1e-8)
    relative_l2 = float((diff.norm() / denom).item())
    atol, rtol = tolerance_for_dtype(dtype)
    passed = bool(torch.allclose(reference, optimized, atol=atol, rtol=rtol))
    return ValidationResult(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        dtype=dtype,
        causal=causal,
        max_abs_error=max_abs,
        mean_abs_error=mean_abs,
        relative_l2_error=relative_l2,
        atol=atol,
        rtol=rtol,
        passed=passed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Triton fused-attention output against a PyTorch baseline.")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-heads", type=int, required=True)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--dtype", type=str, choices=["fp16", "bf16"], required=True)
    parser.add_argument("--causal", type=int, choices=[0, 1], default=1)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logger = get_logger("validate_attention")
    result = validate_attention(
        batch_size=args.batch_size,
        num_heads=args.num_heads,
        seq_len=args.seq_len,
        head_dim=args.head_dim,
        dtype=args.dtype,
        causal=bool(args.causal),
        seed=args.seed,
    )
    logger.info("Validation result: %s", asdict(result))
    if not result.passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

```

## profiling/distributed/.gitkeep

```

```

## profiling/inference/.gitkeep

```

```

## profiling/smoke/.gitkeep

```

```

## pyproject.toml

```
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ml-systems-optimization-suite"
version = "0.1.0"
description = "Inference and distributed-training optimization portfolio project using PyTorch, Triton, CUDA, and NCCL."
readme = "README.md"
requires-python = ">=3.10"
authors = [
  {name = "Portfolio Project"}
]
dependencies = [
  "torch>=2.2",
  "PyYAML>=6.0",
  "pandas>=2.0",
  "matplotlib>=3.8",
  "numpy>=1.26",
  "pytest>=8.0",
  "typing_extensions>=4.9",
]

[tool.setuptools.packages.find]
include = ["mlsys_opt*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"

```

## requirements.txt

```
torch>=2.2
PyYAML>=6.0
pandas>=2.0
matplotlib>=3.8
numpy>=1.26
pytest>=8.0
typing_extensions>=4.9

```

## scripts/_bootstrap.py

```
from __future__ import annotations

import sys
from pathlib import Path


def bootstrap_project_root() -> Path:
    """Add the repository root to sys.path for direct script execution.

    This keeps commands like ``python scripts/install_check.py`` working
    from the repository root without requiring an editable install first.
    """
    root = Path(__file__).resolve().parents[1]
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root

```

## scripts/build_repo_dump.py

```
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "FULL_REPO_DUMP.md"

EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", "cpp/build"}
EXCLUDED_SUFFIXES = {".png", ".json", ".csv", ".qdrep", ".nsys-rep", ".ncu-rep"}


def should_skip(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDED_DIRS:
            return True
    if path.suffix in EXCLUDED_SUFFIXES:
        return True
    return False


def main() -> None:
    lines: list[str] = ["# Full Repository Dump", ""]
    for path in sorted(ROOT.rglob("*")):
        if path.is_dir() or path == OUTPUT or should_skip(path):
            continue
        rel = path.relative_to(ROOT)
        lines.append(f"## {rel.as_posix()}")
        lines.append("")
        lines.append("```")
        lines.append(path.read_text(encoding="utf-8"))
        lines.append("```")
        lines.append("")
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

```

## scripts/install_check.py

```
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from _bootstrap import bootstrap_project_root

REPO_ROOT = bootstrap_project_root()

import torch

from mlsys_opt.common.env import get_device_info
from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import describe_support


def _safe_nccl_version() -> str | None:
    try:
        version = torch.cuda.nccl.version()
        if version is None:
            return None
        if isinstance(version, tuple):
            return '.'.join(str(part) for part in version)
        return str(version)
    except Exception:
        return None


def main() -> None:
    info = get_device_info()
    report = {
        'repo_root': str(REPO_ROOT),
        'python_executable': sys.executable,
        'torchrun_on_path': shutil.which('torchrun'),
        'configs_dir': str(CONFIGS_DIR),
        'device_info': info.__dict__,
        'nccl_version': _safe_nccl_version(),
        'triton_support': describe_support(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))

    if not info.cuda_available:
        print(
            'WARNING: CUDA is not available. GPU benchmarks will not run. '
            'Use pytest and the CPU/Gloo smoke path first.',
            file=sys.stderr,
        )
        return

    try:
        probe = torch.randn(16, 16, device='cuda')
        print(f'CUDA allocation probe succeeded on {info.device_name}; tensor mean={probe.mean().item():.6f}')
    except Exception as exc:
        raise SystemExit(f'CUDA appears visible but a CUDA allocation probe failed: {exc}') from exc

    if not info.triton_available:
        print(
            'WARNING: Triton is not importable. The Triton fused-attention path will be skipped, '
            'but the baseline inference path and DDP path can still be exercised.',
            file=sys.stderr,
        )


if __name__ == '__main__':
    main()

```

## scripts/make_plots.py

```
from __future__ import annotations

from _bootstrap import bootstrap_project_root

bootstrap_project_root()

import matplotlib

matplotlib.use('Agg')

import pandas as pd

from mlsys_opt.common.paths import BENCHMARK_PLOTS_DIR, BENCHMARK_RESULTS_DIR


def _save_bar_plot(df: pd.DataFrame, *, ylabel: str, title: str, output_name: str, subdir: str) -> None:
    if df.empty:
        return
    output = BENCHMARK_PLOTS_DIR / subdir / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    ax = df.plot(kind='bar', figsize=(12, 6))
    fig = ax.get_figure()
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output)
    fig.clf()


def _save_line_plot(df: pd.DataFrame, *, ylabel: str, title: str, output_name: str, subdir: str) -> None:
    if df.empty:
        return
    output = BENCHMARK_PLOTS_DIR / subdir / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    ax = df.plot(marker='o', figsize=(10, 5))
    fig = ax.get_figure()
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output)
    fig.clf()


def maybe_plot_inference() -> None:
    input_path = BENCHMARK_RESULTS_DIR / 'inference' / 'final_inference_results.csv'
    if not input_path.exists():
        return
    df = pd.read_csv(input_path)
    if df.empty or 'implementation' not in df.columns:
        return

    throughput_df = df[df['status'].fillna('ok').isin(['ok', 'validation_failed'])].copy()
    if not throughput_df.empty and 'tokens_per_sec' in throughput_df.columns:
        pivot = throughput_df.pivot_table(
            index='workload_name',
            columns='implementation',
            values='tokens_per_sec',
            aggfunc='first',
        )
        _save_bar_plot(
            pivot,
            ylabel='Tokens / sec',
            title='Inference throughput by workload',
            output_name='tokens_per_sec.png',
            subdir='inference',
        )

    if 'p95_ms' in df.columns:
        pivot = df.pivot_table(index='workload_name', columns='implementation', values='p95_ms', aggfunc='first')
        _save_bar_plot(
            pivot,
            ylabel='P95 latency (ms)',
            title='Inference P95 latency by workload',
            output_name='p95_latency.png',
            subdir='inference',
        )


def maybe_plot_distributed() -> None:
    input_path = BENCHMARK_RESULTS_DIR / 'distributed' / 'final_ddp_results.csv'
    if not input_path.exists():
        return
    df = pd.read_csv(input_path)
    if df.empty:
        return

    ok_df = df[df['status'].fillna('ok') == 'ok'].copy() if 'status' in df.columns else df
    if {'world_size', 'label', 'samples_per_sec'}.issubset(ok_df.columns):
        pivot = ok_df.pivot_table(index='world_size', columns='label', values='samples_per_sec', aggfunc='first')
        _save_line_plot(
            pivot,
            ylabel='Samples / sec',
            title='Distributed throughput',
            output_name='throughput.png',
            subdir='distributed',
        )

    if {'world_size', 'label', 'scaling_efficiency'}.issubset(ok_df.columns):
        pivot = ok_df.pivot_table(index='world_size', columns='label', values='scaling_efficiency', aggfunc='first')
        _save_line_plot(
            pivot,
            ylabel='Scaling efficiency',
            title='Scaling efficiency by GPU count',
            output_name='scaling_efficiency.png',
            subdir='distributed',
        )


def main() -> None:
    maybe_plot_inference()
    maybe_plot_distributed()


if __name__ == '__main__':
    main()

```

## scripts/run_attention_validation.sh

```
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m mlsys_opt.kernel_optimization.validate_attention   --batch-size 2   --num-heads 8   --seq-len 128   --head-dim 64   --dtype fp16   --causal 1

```

## scripts/run_ddp_bench.sh

```
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m mlsys_opt.distributed_training.benchmark_distributed   --baseline-config configs/distributed/baseline.yaml   --tuned-config configs/distributed/tuned.yaml   --gpu-counts auto   --output benchmarks/results/distributed/final_ddp_results.csv

```

## scripts/run_inference_bench.sh

```
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m mlsys_opt.kernel_optimization.benchmark_attention   --config configs/workloads.yaml   --mode compare   --output benchmarks/results/inference/final_inference_results.csv

```

## tests/conftest.py

```
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

```

## tests/test_attention_baseline.py

```
from __future__ import annotations

import torch

from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors, manual_attention


def test_manual_attention_output_shape_cpu() -> None:
    q, k, v = build_attention_tensors(
        batch_size=2,
        num_heads=4,
        seq_len=16,
        head_dim=32,
        dtype="fp32",
        device="cpu",
        seed=1,
    )
    out = manual_attention(q, k, v, is_causal=True)
    assert out.shape == q.shape
    assert out.dtype == q.dtype


def test_manual_attention_noncausal_differs_from_causal() -> None:
    q, k, v = build_attention_tensors(
        batch_size=1,
        num_heads=2,
        seq_len=8,
        head_dim=16,
        dtype="fp32",
        device="cpu",
        seed=7,
    )
    causal = manual_attention(q, k, v, is_causal=True)
    noncausal = manual_attention(q, k, v, is_causal=False)
    assert not torch.allclose(causal, noncausal)

```

## tests/test_benchmarking_utils.py

```
from __future__ import annotations

from mlsys_opt.common.benchmarking import benchmark_callable


def test_benchmark_callable_cpu() -> None:
    counter = {"value": 0}

    def fn() -> None:
        counter["value"] += 1

    stats = benchmark_callable(fn, warmup=2, iterations=5, use_cuda_timing=False)
    assert stats.iterations == 5
    assert counter["value"] == 7
    assert stats.mean_ms >= 0

```

## tests/test_configs.py

```
from __future__ import annotations

from pathlib import Path

import yaml

from mlsys_opt.common.paths import CONFIGS_DIR


def test_workload_config_exists_and_loads() -> None:
    path = CONFIGS_DIR / "workloads.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "workloads" in payload
    assert "smoke" in payload["workloads"]


def test_distributed_configs_exist() -> None:
    for name in ["baseline.yaml", "tuned.yaml"]:
        path = CONFIGS_DIR / "distributed" / name
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "run" in payload
        assert "model" in payload
        assert "optimizer" in payload
        assert "data" in payload

```

## tests/test_ddp_config.py

```
from __future__ import annotations

import yaml

from mlsys_opt.common.paths import CONFIGS_DIR


def test_tuned_bucket_cap_set() -> None:
    payload = yaml.safe_load((CONFIGS_DIR / "distributed" / "tuned.yaml").read_text(encoding="utf-8"))
    assert payload["run"]["ddp"]["bucket_cap_mb"] == 6
    assert payload["run"]["ddp"]["gradient_as_bucket_view"] is True

```

## tests/test_distributed_helpers.py

```
from __future__ import annotations

from mlsys_opt.distributed_training.benchmark_distributed import parse_gpu_counts


def test_parse_gpu_counts_auto() -> None:
    assert parse_gpu_counts('auto', 4) == [1, 2, 4]
    assert parse_gpu_counts('auto', 1) == [1]
    assert parse_gpu_counts('auto', 0) == []


def test_parse_gpu_counts_explicit() -> None:
    assert parse_gpu_counts('4,2,2,1', 8) == [1, 2, 4]

```

## tests/test_gpt_like.py

```
from __future__ import annotations

import torch

from mlsys_opt.distributed_training.models.gpt_like import GPTLikeConfig, GPTLikeLM


def test_gpt_like_forward_shape() -> None:
    cfg = GPTLikeConfig(
        vocab_size=1024,
        seq_len=32,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
    )
    model = GPTLikeLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    logits = model(x)
    assert logits.shape == (2, 32, cfg.vocab_size)

```

## tests/test_io.py

```
from __future__ import annotations

import csv
from pathlib import Path

from mlsys_opt.common.io import write_csv


def test_write_csv_unions_fieldnames(tmp_path: Path) -> None:
    path = tmp_path / 'out.csv'
    write_csv(path, [{'a': 1, 'b': 2}, {'a': 3, 'c': 4}])
    with path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == ['a', 'b', 'c']
    assert rows[1]['c'] == '4'

```

## tests/test_scripts.py

```
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_install_check_script_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'install_check.py')],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'device_info' in result.stdout


def test_make_plots_script_runs_without_results() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'make_plots.py')],
        cwd=ROOT,
        check=True,
    )

```

## tests/test_validation.py

```
from __future__ import annotations

import pytest
import torch

from mlsys_opt.common.validation import parse_dtype, tolerance_for_dtype, validate_attention_dimensions


def test_parse_dtype_known_values() -> None:
    assert parse_dtype("fp16") == torch.float16
    assert parse_dtype("bf16") == torch.bfloat16
    assert parse_dtype("fp32") == torch.float32


def test_invalid_head_dim_raises() -> None:
    with pytest.raises(ValueError):
        validate_attention_dimensions(batch_size=1, num_heads=8, seq_len=128, head_dim=96)


def test_tolerance_lookup() -> None:
    atol, rtol = tolerance_for_dtype("fp16")
    assert atol > 0
    assert rtol > 0

```

## tests/test_workloads.py

```
from __future__ import annotations

from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.kernel_optimization.benchmark_attention import load_workloads


def test_load_workloads_smoke_only_excludes_stretch() -> None:
    workloads = load_workloads(CONFIGS_DIR / 'workloads.yaml', include_stretch=False)
    groups = {item['group'] for item in workloads}
    assert 'smoke' in groups
    assert 'stretch' not in groups

```
