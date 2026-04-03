from __future__ import annotations

from mlsys_opt.distributed_training.benchmark_distributed import parse_gpu_counts


def test_parse_gpu_counts_auto() -> None:
    assert parse_gpu_counts('auto', 4) == [1, 2, 4]
    assert parse_gpu_counts('auto', 1) == [1]
    assert parse_gpu_counts('auto', 0) == []


def test_parse_gpu_counts_explicit() -> None:
    assert parse_gpu_counts('4,2,2,1', 8) == [1, 2, 4]
