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
