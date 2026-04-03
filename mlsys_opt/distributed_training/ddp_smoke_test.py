from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.distributed_training.ddp_utils import all_reduce_mean, cleanup_distributed, setup_distributed


def main() -> None:
    ctx = setup_distributed(backend='nccl' if torch.cuda.is_available() else 'gloo')
    logger = get_logger('ddp_smoke_test', rank=ctx.rank)

    try:
        model = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 16)).to(ctx.device)
        if ctx.is_distributed:
            model = DDP(model, device_ids=[ctx.local_rank] if ctx.device.type == 'cuda' else None)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(8, 32, device=ctx.device)
        loss = model(x).pow(2).mean()
        loss.backward()
        optimizer.step()

        reduced_loss = all_reduce_mean(loss.detach().float()).item()
        logger.info(
            'DDP smoke test completed successfully on device=%s world_size=%d reduced_loss=%.6f',
            ctx.device,
            ctx.world_size,
            reduced_loss,
        )
    finally:
        cleanup_distributed()


if __name__ == '__main__':
    main()
