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
