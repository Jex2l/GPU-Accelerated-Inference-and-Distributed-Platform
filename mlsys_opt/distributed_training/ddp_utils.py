from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_distributed: bool
    backend: str


def setup_distributed(backend: str = 'nccl') -> DistributedContext:
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_distributed = world_size > 1

    if is_distributed:
        if backend == 'nccl':
            if not torch.cuda.is_available():
                raise RuntimeError('NCCL backend requires CUDA, but CUDA is not available.')
            if torch.cuda.device_count() <= local_rank:
                raise RuntimeError(
                    f'LOCAL_RANK={local_rank} is invalid because only {torch.cuda.device_count()} CUDA device(s) are visible.'
                )
            torch.cuda.set_device(local_rank)
            device = torch.device('cuda', local_rank)
        elif backend == 'gloo':
            if torch.cuda.is_available() and torch.cuda.device_count() > local_rank:
                torch.cuda.set_device(local_rank)
                device = torch.device('cuda', local_rank)
            else:
                device = torch.device('cpu')
        else:
            raise ValueError(f'Unsupported distributed backend: {backend}')

        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                timeout=timedelta(minutes=30),
            )
    else:
        if torch.cuda.is_available():
            device = torch.device('cuda', 0)
            torch.cuda.set_device(device)
        else:
            device = torch.device('cpu')

    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_distributed=is_distributed,
        backend=backend,
    )


def barrier_if_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    reduced = value.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced
