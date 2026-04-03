#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m mlsys_opt.distributed_training.benchmark_distributed   --baseline-config configs/distributed/baseline.yaml   --tuned-config configs/distributed/tuned.yaml   --gpu-counts auto   --output benchmarks/results/distributed/final_ddp_results.csv
