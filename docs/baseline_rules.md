# Baseline Rules

A benchmark is only credible when the baseline is locked before tuning starts.

## Inference baseline rules
- Use the same `batch_size`, `num_heads`, `seq_len`, `head_dim`, `dtype`, and causal mode for both paths.
- Warmup count and timed iterations must match exactly.
- The PyTorch baseline must remain a clear reference implementation and must not silently swap to a different optimized kernel without being documented.
- Report correctness deltas before reporting speedups.

## Distributed baseline rules
- Keep the model architecture fixed.
- Keep sequence length and micro-batch size fixed for a comparison pair.
- Keep AMP dtype fixed.
- Change only one tuning dimension at a time when isolating impact.
- Bucket sweeps must hold all other training knobs constant.

## Reporting rules
- Do not mix runs from different hardware in one speedup claim.
- Do not compare a cold run against a warm cached run.
- Do not use the best baseline run against the average tuned run or vice versa.
- Save raw outputs and command lines before summarizing.
