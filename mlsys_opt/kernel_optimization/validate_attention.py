from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

import torch

from mlsys_opt.common.env import require_cuda, triton_available
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.validation import tolerance_for_dtype
from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors, manual_attention
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import triton_fused_attention


@dataclass
class ValidationResult:
    batch_size: int
    num_heads: int
    seq_len: int
    head_dim: int
    dtype: str
    causal: bool
    max_abs_error: float
    mean_abs_error: float
    relative_l2_error: float
    atol: float
    rtol: float
    passed: bool


def validate_attention(
    *,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: str,
    causal: bool,
    seed: int = 17,
) -> ValidationResult:
    require_cuda()
    if not triton_available():
        raise RuntimeError(
            'Triton is not importable; cannot validate the Triton fused-attention path. '
            'Install Triton or switch to baseline-only benchmarking.'
        )
    q, k, v = build_attention_tensors(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        dtype=dtype,
        device='cuda',
        seed=seed,
    )
    with torch.no_grad():
        reference = manual_attention(q, k, v, is_causal=causal)
        optimized = triton_fused_attention(q, k, v, is_causal=causal)

    diff = (reference - optimized).float()
    max_abs = float(diff.abs().max().item())
    mean_abs = float(diff.abs().mean().item())
    denom = torch.clamp(reference.float().norm(), min=1e-8)
    relative_l2 = float((diff.norm() / denom).item())
    atol, rtol = tolerance_for_dtype(dtype)
    passed = bool(torch.allclose(reference, optimized, atol=atol, rtol=rtol))
    return ValidationResult(
        batch_size=batch_size,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        dtype=dtype,
        causal=causal,
        max_abs_error=max_abs,
        mean_abs_error=mean_abs,
        relative_l2_error=relative_l2,
        atol=atol,
        rtol=rtol,
        passed=passed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Validate Triton fused-attention output against a PyTorch baseline.')
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--num-heads', type=int, required=True)
    parser.add_argument('--seq-len', type=int, required=True)
    parser.add_argument('--head-dim', type=int, required=True)
    parser.add_argument('--dtype', type=str, choices=['fp16', 'bf16'], required=True)
    parser.add_argument('--causal', type=int, choices=[0, 1], default=1)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--json', action='store_true', help='Emit the validation result as JSON to stdout.')
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logger = get_logger('validate_attention')
    try:
        result = validate_attention(
            batch_size=args.batch_size,
            num_heads=args.num_heads,
            seq_len=args.seq_len,
            head_dim=args.head_dim,
            dtype=args.dtype,
            causal=bool(args.causal),
            seed=args.seed,
        )
    except Exception as exc:
        message = (
            f'Attention validation could not run: {exc} '\
            'This command requires a CUDA-capable machine with Triton importable. '\
            'Run `python scripts/install_check.py` first, or use the DDP smoke path and pytest on CPU-only systems.'
        )
        logger.error(message)
        print(message, file=sys.stderr)
        raise SystemExit(2) from exc

    payload = asdict(result)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        logger.info('Validation result: %s', payload)

    if not result.passed:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
