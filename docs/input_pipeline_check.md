# Input Pipeline Check

The distributed benchmarks in this repo intentionally default to synthetic token generation on-device or with negligible host overhead.

## Why
The goal is to isolate DDP and NCCL behavior. If the dataloader becomes the bottleneck, the communication story becomes ambiguous.

## What to verify on a target machine
- GPU utilization stays healthy
- data generation time is negligible relative to step time
- no host-side stalls dominate the timeline
- turning on a more complex dataloader does not suddenly change the interpretation of the communication results
