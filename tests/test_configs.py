from __future__ import annotations

from pathlib import Path

import yaml

from mlsys_opt.common.paths import CONFIGS_DIR


def test_workload_config_exists_and_loads() -> None:
    path = CONFIGS_DIR / "workloads.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "workloads" in payload
    assert "smoke" in payload["workloads"]


def test_distributed_configs_exist() -> None:
    for name in ["baseline.yaml", "tuned.yaml"]:
        path = CONFIGS_DIR / "distributed" / name
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "run" in payload
        assert "model" in payload
        assert "optimizer" in payload
        assert "data" in payload
