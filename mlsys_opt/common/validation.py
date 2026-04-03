from __future__ import annotations

from typing import Iterable

import torch

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def parse_dtype(dtype: str) -> torch.dtype:
    normalized = dtype.lower()
    if normalized not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype}'. Supported values: {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[normalized]


def dtype_name(dtype: torch.dtype) -> str:
    for name, value in DTYPE_MAP.items():
        if value == dtype:
            return name
    return str(dtype)


def tolerance_for_dtype(dtype: str) -> tuple[float, float]:
    normalized = dtype.lower()
    if normalized == "fp16":
        return 5e-2, 5e-2
    if normalized == "bf16":
        return 8e-2, 8e-2
    if normalized == "fp32":
        return 1e-4, 1e-4
    raise ValueError(f"Unsupported dtype for tolerance lookup: {dtype}")


def validate_attention_dimensions(
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
) -> None:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if num_heads <= 0:
        raise ValueError("num_heads must be positive.")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")
    if head_dim <= 0:
        raise ValueError("head_dim must be positive.")
    if head_dim not in (16, 32, 64, 128):
        raise ValueError(
            "Supported head dimensions are 16, 32, 64, and 128. "
            "This repository targets 64 and 128 for benchmarked runs."
        )


def validate_qkv_tensors(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"Q, K, and V must have identical shapes. Got {q.shape}, {k.shape}, and {v.shape}.")
    if q.ndim != 4:
        raise ValueError(f"Expected tensors shaped [batch, heads, seq, head_dim], got ndim={q.ndim}.")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q, K, and V must be on the same device.")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q, K, and V must have the same dtype.")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("Q, K, and V must be contiguous for the Triton fused-attention path.")


def validate_positive_ints(values: Iterable[tuple[str, int]]) -> None:
    for name, value in values:
        if value <= 0:
            raise ValueError(f"{name} must be positive; got {value}.")
