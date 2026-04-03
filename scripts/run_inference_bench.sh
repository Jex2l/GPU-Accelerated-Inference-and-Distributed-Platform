#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m mlsys_opt.kernel_optimization.benchmark_attention   --config configs/workloads.yaml   --mode compare   --output benchmarks/results/inference/final_inference_results.csv
