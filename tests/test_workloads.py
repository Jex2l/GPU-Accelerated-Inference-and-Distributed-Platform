from __future__ import annotations

from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.kernel_optimization.benchmark_attention import load_workloads


def test_load_workloads_smoke_only_excludes_stretch() -> None:
    workloads = load_workloads(CONFIGS_DIR / 'workloads.yaml', include_stretch=False)
    groups = {item['group'] for item in workloads}
    assert 'smoke' in groups
    assert 'stretch' not in groups
