from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from _bootstrap import bootstrap_project_root

REPO_ROOT = bootstrap_project_root()

import torch

from mlsys_opt.common.env import get_device_info
from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import describe_support


def _safe_nccl_version() -> str | None:
    try:
        version = torch.cuda.nccl.version()
        if version is None:
            return None
        if isinstance(version, tuple):
            return '.'.join(str(part) for part in version)
        return str(version)
    except Exception:
        return None


def main() -> None:
    info = get_device_info()
    report = {
        'repo_root': str(REPO_ROOT),
        'python_executable': sys.executable,
        'torchrun_on_path': shutil.which('torchrun'),
        'configs_dir': str(CONFIGS_DIR),
        'device_info': info.__dict__,
        'nccl_version': _safe_nccl_version(),
        'triton_support': describe_support(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))

    if not info.cuda_available:
        print(
            'WARNING: CUDA is not available. GPU benchmarks will not run. '
            'Use pytest and the CPU/Gloo smoke path first.',
            file=sys.stderr,
        )
        return

    try:
        probe = torch.randn(16, 16, device='cuda')
        print(f'CUDA allocation probe succeeded on {info.device_name}; tensor mean={probe.mean().item():.6f}')
    except Exception as exc:
        raise SystemExit(f'CUDA appears visible but a CUDA allocation probe failed: {exc}') from exc

    if not info.triton_available:
        print(
            'WARNING: Triton is not importable. The Triton fused-attention path will be skipped, '
            'but the baseline inference path and DDP path can still be exercised.',
            file=sys.stderr,
        )


if __name__ == '__main__':
    main()
