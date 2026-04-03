from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import yaml

from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.common.validation import validate_qkv_tensors
from .availability import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl


    @triton.jit
    def _fused_attention_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qk,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kk,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vk,
        stride_ob,
        stride_oh,
        stride_om,
        stride_ok,
        batch_size,
        num_heads,
        seq_len,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_bh = tl.program_id(axis=1)

        batch_id = pid_bh // num_heads
        head_id = pid_bh % num_heads

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = (
            q_ptr
            + batch_id * stride_qb
            + head_id * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qk
        )
        q = tl.load(q_ptrs, mask=(offs_m[:, None] < seq_len), other=0.0)

        m_i = tl.full((BLOCK_M,), -float('inf'), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        for n_start in range(0, seq_len, BLOCK_N):
            k_ptrs = (
                k_ptr
                + batch_id * stride_kb
                + head_id * stride_kh
                + offs_d[:, None] * stride_kk
                + (n_start + offs_n)[None, :] * stride_kn
            )
            v_ptrs = (
                v_ptr
                + batch_id * stride_vb
                + head_id * stride_vh
                + (n_start + offs_n)[:, None] * stride_vn
                + offs_d[None, :] * stride_vk
            )

            k = tl.load(k_ptrs, mask=(n_start + offs_n)[None, :] < seq_len, other=0.0)
            v = tl.load(v_ptrs, mask=(n_start + offs_n)[:, None] < seq_len, other=0.0)

            qk = tl.dot(q, k) * sm_scale

            if IS_CAUSAL:
                causal_mask = offs_m[:, None] >= (n_start + offs_n[None, :])
                qk = tl.where(causal_mask, qk, -float('inf'))

            block_m = tl.max(qk, axis=1)
            m_ij = tl.maximum(m_i, block_m)
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = (
            o_ptr
            + batch_id * stride_ob
            + head_id * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_ok
        )
        tl.store(o_ptrs, acc.to(q.dtype), mask=(offs_m[:, None] < seq_len))


@dataclass(frozen=True)
class KernelConfig:
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _load_default_config() -> dict:
    path = CONFIGS_DIR / 'kernel' / 'final_kernel_config.yaml'
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def suggest_kernel_config(seq_len: int, head_dim: int, dtype: torch.dtype) -> KernelConfig:
    config_doc = _load_default_config()
    recommended = config_doc['defaults']['recommended']
    if seq_len >= 1024 and dtype == torch.bfloat16:
        selected = recommended['long_sequences_bf16']
    elif seq_len >= 1024:
        selected = recommended['long_sequences']
    else:
        selected = recommended['short_sequences']
    return KernelConfig(
        block_m=int(selected['block_m']),
        block_n=int(selected['block_n']),
        num_warps=int(selected['num_warps']),
        num_stages=int(selected['num_stages']),
    )


def validate_triton_attention_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    validate_qkv_tensors(q, k, v)
    if not q.is_cuda:
        raise RuntimeError('Triton fused attention requires CUDA tensors.')
    if not HAS_TRITON:
        raise RuntimeError('Triton is not installed; fused attention is unavailable.')
    head_dim = q.shape[-1]
    if head_dim not in (16, 32, 64, 128):
        raise ValueError(f'Unsupported head_dim={head_dim}. Supported values: 16, 32, 64, 128.')
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f'Unsupported dtype for Triton fused attention: {q.dtype}. Supported dtypes: fp16 and bf16.'
        )
    if q.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('The active CUDA device does not report bf16 support, but bf16 attention was requested.')
    config_doc = _load_default_config()
    max_seq_len = int(config_doc['defaults']['max_seq_len'])
    if q.shape[2] > max_seq_len:
        raise ValueError(
            f'seq_len={q.shape[2]} exceeds the configured maximum supported seq_len={max_seq_len} for this repo.'
        )


def triton_fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    config: KernelConfig | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    validate_triton_attention_inputs(q, k, v)
    batch_size, num_heads, seq_len, head_dim = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    if config is None:
        config = suggest_kernel_config(seq_len=seq_len, head_dim=head_dim, dtype=q.dtype)

    out = torch.empty_like(q)
    grid = (triton.cdiv(seq_len, config.block_m), batch_size * num_heads)

    _fused_attention_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        batch_size,
        num_heads,
        seq_len,
        scale,
        HEAD_DIM=head_dim,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        IS_CAUSAL=1 if is_causal else 0,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return out


def describe_support() -> dict[str, object]:
    config_doc = _load_default_config()
    return {
        'triton_available': HAS_TRITON,
        'supported_head_dims': [16, 32, 64, 128],
        'supported_dtypes': ['fp16', 'bf16'],
        'max_seq_len': int(config_doc['defaults']['max_seq_len']),
        'notes': [
            'Forward-only fused attention kernel.',
            'Primary benchmark targets are head_dim 64 and 128.',
            'Q, K, and V must be contiguous and shaped [batch, heads, seq, head_dim].',
        ],
    }
