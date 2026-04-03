from __future__ import annotations

import torch

from .availability import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_softmax_kernel(
        input_ptr,
        output_ptr,
        stride_input_row,
        stride_output_row,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(axis=0)
        row_start = row_idx * stride_input_row
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        row = tl.load(input_ptr + row_start + offsets, mask=mask, other=-float("inf"))
        row = row - tl.max(row, axis=0)
        numerators = tl.exp(row)
        denominator = tl.sum(numerators, axis=0)
        output = numerators / denominator
        tl.store(output_ptr + row_idx * stride_output_row + offsets, output, mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; fused_softmax is unavailable.")
    if not x.is_cuda:
        raise RuntimeError("Triton fused_softmax requires CUDA tensors.")
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D tensor, got shape {tuple(x.shape)}.")
    n_rows, n_cols = x.shape
    block_size = 1
    while block_size < n_cols:
        block_size *= 2
    out = torch.empty_like(x)
    _fused_softmax_kernel[(n_rows,)](
        x,
        out,
        x.stride(0),
        out.stride(0),
        n_cols,
        BLOCK_SIZE=block_size,
    )
    return out
