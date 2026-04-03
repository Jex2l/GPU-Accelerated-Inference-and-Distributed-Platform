# Metrics and Formulas

## Inference metrics

### Tokens per second
For full-sequence attention benchmarking in this repo:

```text
tokens_per_sec = (batch_size * seq_len) / median_latency_seconds
```

This is a workload-normalized throughput metric for the attention operator. We keep `num_heads`, `head_dim`, `dtype`, and causal mode fixed when comparing runs.

### Mean latency
Arithmetic mean of timed iteration latencies after warmup.

### Median latency
50th percentile latency across timed iterations after warmup. This is the default denominator for throughput calculations because it is less sensitive to outliers than the mean.

### P95 latency
95th percentile latency across timed iterations after warmup.

### Correctness deltas
- `max_abs_error = max(abs(y_ref - y_opt))`
- `mean_abs_error = mean(abs(y_ref - y_opt))`
- `relative_l2 = ||y_ref - y_opt|| / max(||y_ref||, eps)`

## Distributed training metrics

### Step time
Elapsed wall-clock time for one optimization step, including forward, backward, optimizer step, and synchronization required for stable measurement.

### Samples per second
```text
samples_per_sec = effective_global_batch / mean_step_time_seconds
```

### Tokens per second
```text
tokens_per_sec = (effective_global_batch * seq_len) / mean_step_time_seconds
```

### Scaling efficiency
```text
scaling_efficiency = (throughput_n / throughput_1gpu) / n
```

### Communication share
When profiler evidence is available, estimate the share of time spent in communication collectives relative to the total step time. This is supplemental evidence, not the only basis for a claim.

## Measurement discipline
- Warmup iterations are never mixed into timed measurements.
- The same timing method is used across compared runs.
- CUDA measurements synchronize before reading timestamps.
- Summary artifacts are saved to CSV and JSON, not just stdout.
