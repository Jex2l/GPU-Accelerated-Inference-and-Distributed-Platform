from __future__ import annotations

import importlib.util
import platform
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class DeviceInfo:
    platform: str
    python_version: str
    torch_version: str
    cuda_available: bool
    cuda_device_count: int
    device_name: Optional[str]
    torch_cuda_version: Optional[str]
    triton_available: bool


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def get_device_info() -> DeviceInfo:
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return DeviceInfo(
        platform=platform.platform(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        device_name=device_name,
        torch_cuda_version=torch.version.cuda,
        triton_available=triton_available(),
    )


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is required for this operation, but torch.cuda.is_available() returned False. '
            'Run `python scripts/install_check.py` first to confirm your PyTorch build, visible GPU count, '
            'and CUDA/Triton support before launching GPU benchmarks.'
        )


def require_triton() -> None:
    if not triton_available():
        raise RuntimeError(
            'Triton is required for this operation but is not importable in the current environment. '
            'Use `python scripts/install_check.py` to confirm environment readiness.'
        )


def validate_min_gpu_count(required: int) -> None:
    require_cuda()
    count = torch.cuda.device_count()
    if count < required:
        raise RuntimeError(
            f'Operation requires at least {required} CUDA device(s), but only {count} visible device(s) were found.'
        )
