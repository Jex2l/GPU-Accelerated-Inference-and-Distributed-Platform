from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import torch


@dataclass
class BenchmarkStats:
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    iterations: int
    warmup: int
    tokens_per_sec: float | None = None
    peak_memory_bytes: int | None = None

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def benchmark_callable(
    fn: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
    use_cuda_timing: bool,
    tokens_processed: int | None = None,
    capture_memory: bool = False,
) -> BenchmarkStats:
    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0.")

    for _ in range(warmup):
        fn()
    if use_cuda_timing:
        torch.cuda.synchronize()
        if capture_memory:
            torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    for _ in range(iterations):
        if use_cuda_timing:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            latencies_ms.append(float(start.elapsed_time(end)))
        else:
            start = time.perf_counter()
            fn()
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    median_ms = statistics.median(latencies_ms)
    tokens_per_sec = None
    if tokens_processed is not None and median_ms > 0:
        tokens_per_sec = float(tokens_processed / (median_ms / 1000.0))

    peak_memory_bytes = torch.cuda.max_memory_allocated() if use_cuda_timing and capture_memory else None
    return BenchmarkStats(
        mean_ms=float(statistics.mean(latencies_ms)),
        median_ms=float(median_ms),
        p95_ms=float(percentile(latencies_ms, 0.95)),
        min_ms=float(min(latencies_ms)),
        max_ms=float(max(latencies_ms)),
        std_ms=float(statistics.pstdev(latencies_ms)),
        iterations=iterations,
        warmup=warmup,
        tokens_per_sec=tokens_per_sec,
        peak_memory_bytes=peak_memory_bytes,
    )
