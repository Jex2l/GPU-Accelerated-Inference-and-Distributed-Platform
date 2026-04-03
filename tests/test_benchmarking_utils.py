from __future__ import annotations

from mlsys_opt.common.benchmarking import benchmark_callable


def test_benchmark_callable_cpu() -> None:
    counter = {"value": 0}

    def fn() -> None:
        counter["value"] += 1

    stats = benchmark_callable(fn, warmup=2, iterations=5, use_cuda_timing=False)
    assert stats.iterations == 5
    assert counter["value"] == 7
    assert stats.mean_ms >= 0
