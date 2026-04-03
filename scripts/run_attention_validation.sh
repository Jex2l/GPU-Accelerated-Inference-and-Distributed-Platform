#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m mlsys_opt.kernel_optimization.validate_attention   --batch-size 2   --num-heads 8   --seq-len 128   --head-dim 64   --dtype fp16   --causal 1
