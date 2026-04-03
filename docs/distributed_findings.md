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
