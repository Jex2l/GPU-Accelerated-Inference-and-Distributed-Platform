# Interview Notes

## 1. What is the project?
This repo has two systems tracks. The first optimizes transformer attention inference using a Triton fused kernel. The second optimizes multi-GPU training throughput using PyTorch DDP and NCCL-aware tuning.

## 2. Why did you pick Triton?
I wanted kernel-level control without immediately dropping into a full custom CUDA extension. Triton exposed the levers I cared about: tiling, warps, stages, masking, and fusion.

## 3. What did you optimize in attention?
The main idea was to reduce intermediate memory traffic and launch overhead by fusing the core attention steps into a single forward kernel, then tune block sizes for different workload buckets.

## 4. How did you keep the benchmark fair?
I fixed shapes, dtype, warmup count, iteration count, and hardware. I compared every optimized run against a saved baseline artifact and checked correctness before using any performance number.

## 5. What did you tune in distributed training?
I focused on communication/computation overlap in DDP, especially `bucket_cap_mb`, while keeping the model and workload fixed. I also used AMP and validated that any gain was not just a batch-size trick.

## 6. Why synthetic data?
Synthetic tokens let me isolate DDP and NCCL behavior without blaming the input pipeline for a communication bottleneck.

## 7. What is the hardest part of the project?
Not writing the code. The hardest part is ensuring the bottleneck diagnosis is correct and the measured speedup is actually attributable to the intended change.

## 8. What would you do next?
I would extend the inference path to KV-cache style decode workloads and add profiler-automated summaries. For training, I would compare more overlap strategies and inspect gradient bucket ordering more deeply.

## 9. What are the limitations?
The Triton path is forward-only and intentionally shape-constrained. The training path is single-node DDP only. The repo favors credibility and explainability over broad framework scope.

## 10. How do you defend the resume bullets?
Every claim is supposed to map back to a config file, a command line, a raw CSV, and a profiler artifact. If I cannot show the receipt, I do not use the number.
