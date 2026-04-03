from __future__ import annotations

import torch

from mlsys_opt.distributed_training.models.gpt_like import GPTLikeConfig, GPTLikeLM


def test_gpt_like_forward_shape() -> None:
    cfg = GPTLikeConfig(
        vocab_size=1024,
        seq_len=32,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
    )
    model = GPTLikeLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    logits = model(x)
    assert logits.shape == (2, 32, cfg.vocab_size)
