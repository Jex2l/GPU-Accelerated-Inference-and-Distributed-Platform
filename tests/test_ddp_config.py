from __future__ import annotations

import yaml

from mlsys_opt.common.paths import CONFIGS_DIR


def test_tuned_bucket_cap_set() -> None:
    payload = yaml.safe_load((CONFIGS_DIR / "distributed" / "tuned.yaml").read_text(encoding="utf-8"))
    assert payload["run"]["ddp"]["bucket_cap_mb"] == 6
    assert payload["run"]["ddp"]["gradient_as_bucket_view"] is True
