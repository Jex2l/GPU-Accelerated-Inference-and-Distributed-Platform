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
