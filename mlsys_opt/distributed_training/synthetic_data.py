from __future__ import annotations

import torch


def synthetic_language_batch(
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    seed: int,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + step)
    tokens = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len + 1),
        generator=generator,
        dtype=torch.long,
    )
    input_ids = tokens[:, :-1].to(device, non_blocking=True)
    targets = tokens[:, 1:].to(device, non_blocking=True)
    return input_ids, targets
