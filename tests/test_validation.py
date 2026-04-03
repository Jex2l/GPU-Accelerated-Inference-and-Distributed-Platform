from __future__ import annotations

import pytest
import torch

from mlsys_opt.common.validation import parse_dtype, tolerance_for_dtype, validate_attention_dimensions


def test_parse_dtype_known_values() -> None:
    assert parse_dtype("fp16") == torch.float16
    assert parse_dtype("bf16") == torch.bfloat16
    assert parse_dtype("fp32") == torch.float32


def test_invalid_head_dim_raises() -> None:
    with pytest.raises(ValueError):
        validate_attention_dimensions(batch_size=1, num_heads=8, seq_len=128, head_dim=96)


def test_tolerance_lookup() -> None:
    atol, rtol = tolerance_for_dtype("fp16")
    assert atol > 0
    assert rtol > 0
