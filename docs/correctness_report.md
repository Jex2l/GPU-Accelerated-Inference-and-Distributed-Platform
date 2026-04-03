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
