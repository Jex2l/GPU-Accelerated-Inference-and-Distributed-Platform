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
