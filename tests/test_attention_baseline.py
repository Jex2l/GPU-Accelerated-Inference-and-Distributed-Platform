from __future__ import annotations

import torch

from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors, manual_attention


def test_manual_attention_output_shape_cpu() -> None:
    q, k, v = build_attention_tensors(
        batch_size=2,
        num_heads=4,
        seq_len=16,
        head_dim=32,
        dtype="fp32",
        device="cpu",
        seed=1,
    )
    out = manual_attention(q, k, v, is_causal=True)
    assert out.shape == q.shape
    assert out.dtype == q.dtype


def test_manual_attention_noncausal_differs_from_causal() -> None:
    q, k, v = build_attention_tensors(
        batch_size=1,
        num_heads=2,
        seq_len=8,
        head_dim=16,
        dtype="fp32",
        device="cpu",
        seed=7,
    )
    causal = manual_attention(q, k, v, is_causal=True)
    noncausal = manual_attention(q, k, v, is_causal=False)
    assert not torch.allclose(causal, noncausal)
