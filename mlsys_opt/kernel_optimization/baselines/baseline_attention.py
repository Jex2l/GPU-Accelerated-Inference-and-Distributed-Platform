from __future__ import annotations

import math

import torch

from mlsys_opt.common.validation import parse_dtype, validate_attention_dimensions, validate_qkv_tensors


def build_attention_tensors(
    *,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: str,
    device: torch.device | str,
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    validate_attention_dimensions(batch_size, num_heads, seq_len, head_dim)
    torch_dtype = parse_dtype(dtype)
    generator = torch.Generator(device=device if str(device).startswith('cuda') else 'cpu')
    generator.manual_seed(seed)
    shape = (batch_size, num_heads, seq_len, head_dim)
    q = torch.randn(shape, device=device, dtype=torch_dtype, generator=generator).contiguous()
    k = torch.randn(shape, device=device, dtype=torch_dtype, generator=generator).contiguous()
    v = torch.randn(shape, device=device, dtype=torch_dtype, generator=generator).contiguous()
    return q, k, v


def manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    scale: float | None = None,
) -> torch.Tensor:
    validate_qkv_tensors(q, k, v)
    _, _, seq_len, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    scores = torch.matmul(q.float(), k.transpose(-2, -1).float()) * scale
    if is_causal:
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float('-inf'))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v.float())
    return out.to(q.dtype).contiguous()
