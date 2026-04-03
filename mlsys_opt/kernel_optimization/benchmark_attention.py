from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from mlsys_opt.common.benchmarking import benchmark_callable
from mlsys_opt.common.env import get_device_info, triton_available
from mlsys_opt.common.io import ensure_dir, write_csv, utc_timestamp
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import CONFIGS_DIR, resolve_repo_path
from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors, manual_attention
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import triton_fused_attention
from mlsys_opt.kernel_optimization.validate_attention import validate_attention


BENCHMARK_SEED = 17


def load_workloads(config_path: Path, include_stretch: bool = True) -> list[dict[str, Any]]:
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    workloads: list[dict[str, Any]] = []
    for group_name, group_items in payload['workloads'].items():
        if group_name == 'stretch' and not include_stretch:
            continue
        for item in group_items:
            workloads.append({'group': group_name, **item})
    return workloads


def _run_impl(
    *,
    impl_name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    fn = (
        (lambda: manual_attention(q, k, v, is_causal=causal))
        if impl_name == 'baseline'
        else (lambda: triton_fused_attention(q, k, v, is_causal=causal))
    )
    stats = benchmark_callable(
        fn,
        warmup=warmup,
        iterations=iterations,
        use_cuda_timing=True,
        tokens_processed=q.shape[0] * q.shape[2],
        capture_memory=True,
    )
    row: dict[str, Any] = {
        'timestamp_utc': utc_timestamp(),
        'implementation': impl_name,
        **stats.to_dict(),
    }
    return row


def _error_row(
    workload_metadata: dict[str, Any],
    impl_name: str,
    bench_warmup: int,
    bench_iters: int,
    error: str,
    *,
    config_path: Path,
    status: str = 'failed',
) -> dict[str, Any]:
    device_info = get_device_info()
    return {
        **workload_metadata,
        'timestamp_utc': utc_timestamp(),
        'config_path': str(config_path),
        'benchmark_seed': BENCHMARK_SEED,
        'device_name': device_info.device_name or '',
        'cuda_device_count': device_info.cuda_device_count,
        'implementation': impl_name,
        'mean_ms': '',
        'median_ms': '',
        'p95_ms': '',
        'min_ms': '',
        'max_ms': '',
        'std_ms': '',
        'iterations': bench_iters,
        'warmup': bench_warmup,
        'tokens_per_sec': '',
        'peak_memory_bytes': '',
        'status': status,
        'error': error,
        'max_abs_error': '',
        'mean_abs_error': '',
        'relative_l2_error': '',
    }


def _implementations_for_mode(mode: str) -> list[str]:
    if mode == 'baseline':
        return ['baseline']
    if mode == 'triton':
        return ['triton']
    return ['baseline', 'triton']


def _unavailable_rows(
    *,
    workloads: list[dict[str, Any]],
    mode: str,
    default_warmup: int,
    default_iterations: int,
    warmup: int | None,
    iterations: int | None,
    reason: str,
    config_path: Path,
    status: str = 'skipped',
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bench_warmup = warmup if warmup is not None else default_warmup
    bench_iters = iterations if iterations is not None else default_iterations
    for workload in workloads:
        workload_metadata = {
            'group': workload['group'],
            'workload_name': workload['name'],
            'batch_size': workload['batch_size'],
            'num_heads': workload['num_heads'],
            'seq_len': workload['seq_len'],
            'head_dim': workload['head_dim'],
            'dtype': workload['dtype'],
            'causal': workload['causal'],
        }
        for impl_name in _implementations_for_mode(mode):
            rows.append(
                _error_row(
                    workload_metadata,
                    impl_name,
                    bench_warmup,
                    bench_iters,
                    reason,
                    config_path=config_path,
                    status=status,
                )
            )
    return rows


def benchmark_workloads(
    *,
    config_path: Path,
    output: Path,
    mode: str,
    include_stretch: bool,
    warmup: int | None,
    iterations: int | None,
) -> list[dict[str, Any]]:
    config_path = resolve_repo_path(config_path)
    output = resolve_repo_path(output)
    logger = get_logger('benchmark_attention')
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    default_warmup = int(payload['metadata']['default_warmup'])
    default_iterations = int(payload['metadata']['default_iterations'])
    workloads = load_workloads(config_path, include_stretch=include_stretch)
    rows: list[dict[str, Any]] = []
    device_info = get_device_info()

    if not torch.cuda.is_available():
        reason = (
            'CUDA is not available. This benchmark suite measures GPU attention performance only. '
            'Run `python scripts/install_check.py` first, then rerun on a CUDA-capable machine. '
            'The CSV was written with skipped rows so downstream plotting and QA steps still behave predictably.'
        )
        logger.warning(reason)
        rows = _unavailable_rows(
            workloads=workloads,
            mode=mode,
            default_warmup=default_warmup,
            default_iterations=default_iterations,
            warmup=warmup,
            iterations=iterations,
            reason=reason,
            config_path=config_path,
            status='skipped',
        )
        write_csv(output, rows)
        logger.info('Wrote %d skipped benchmark row(s) to %s', len(rows), output)
        return rows

    for workload in workloads:
        logger.info('Benchmarking workload=%s', workload['name'])
        bench_warmup = warmup if warmup is not None else default_warmup
        bench_iters = iterations if iterations is not None else default_iterations
        workload_metadata = {
            'group': workload['group'],
            'workload_name': workload['name'],
            'batch_size': workload['batch_size'],
            'num_heads': workload['num_heads'],
            'seq_len': workload['seq_len'],
            'head_dim': workload['head_dim'],
            'dtype': workload['dtype'],
            'causal': workload['causal'],
            'config_path': str(config_path),
            'benchmark_seed': BENCHMARK_SEED,
            'device_name': device_info.device_name or '',
            'cuda_device_count': device_info.cuda_device_count,
        }
        try:
            q, k, v = build_attention_tensors(
                batch_size=int(workload['batch_size']),
                num_heads=int(workload['num_heads']),
                seq_len=int(workload['seq_len']),
                head_dim=int(workload['head_dim']),
                dtype=str(workload['dtype']),
                device='cuda',
                seed=BENCHMARK_SEED,
            )
        except Exception as exc:
            rows.append(_error_row(workload_metadata, 'baseline', bench_warmup, bench_iters, str(exc), config_path=config_path))
            if mode in {'triton', 'compare'}:
                rows.append(_error_row(workload_metadata, 'triton', bench_warmup, bench_iters, str(exc), config_path=config_path))
            continue

        try:
            baseline_row = _run_impl(
                impl_name='baseline',
                q=q,
                k=k,
                v=v,
                causal=bool(workload['causal']),
                warmup=bench_warmup,
                iterations=bench_iters,
            )
            rows.append(
                {
                    **workload_metadata,
                    **baseline_row,
                    'status': 'ok',
                    'error': '',
                    'max_abs_error': '',
                    'mean_abs_error': '',
                    'relative_l2_error': '',
                }
            )
        except Exception as exc:
            rows.append(_error_row(workload_metadata, 'baseline', bench_warmup, bench_iters, str(exc), config_path=config_path))
            if mode == 'baseline':
                continue

        if mode in {'triton', 'compare'}:
            if not triton_available():
                rows.append(
                    _error_row(
                        workload_metadata,
                        'triton',
                        bench_warmup,
                        bench_iters,
                        'Triton is not importable in the active environment. Install the optional gpu extra or run baseline-only mode.',
                        config_path=config_path,
                        status='skipped',
                    )
                )
                continue
            try:
                validation = validate_attention(
                    batch_size=int(workload['batch_size']),
                    num_heads=int(workload['num_heads']),
                    seq_len=int(workload['seq_len']),
                    head_dim=int(workload['head_dim']),
                    dtype=str(workload['dtype']),
                    causal=bool(workload['causal']),
                    seed=BENCHMARK_SEED,
                )
                triton_row = _run_impl(
                    impl_name='triton',
                    q=q,
                    k=k,
                    v=v,
                    causal=bool(workload['causal']),
                    warmup=bench_warmup,
                    iterations=bench_iters,
                )
                rows.append(
                    {
                        **workload_metadata,
                        **triton_row,
                        'status': 'ok' if validation.passed else 'validation_failed',
                        'error': '' if validation.passed else 'Validation tolerances were exceeded for this workload.',
                        'max_abs_error': validation.max_abs_error,
                        'mean_abs_error': validation.mean_abs_error,
                        'relative_l2_error': validation.relative_l2_error,
                    }
                )
            except Exception as exc:
                rows.append(_error_row(workload_metadata, 'triton', bench_warmup, bench_iters, str(exc), config_path=config_path))

    write_csv(output, rows)
    logger.info('Wrote %d benchmark row(s) to %s', len(rows), output)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Benchmark baseline and Triton fused-attention implementations.')
    parser.add_argument('--config', type=Path, default=CONFIGS_DIR / 'workloads.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['baseline', 'triton', 'compare'], default='compare')
    parser.add_argument('--smoke-only', action='store_true', help='Exclude stretch workloads.')
    parser.add_argument('--warmup', type=int, default=None)
    parser.add_argument('--iterations', type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_dir(resolve_repo_path(args.output).parent)
    benchmark_workloads(
        config_path=args.config,
        output=args.output,
        mode=args.mode,
        include_stretch=not args.smoke_only,
        warmup=args.warmup,
        iterations=args.iterations,
    )


if __name__ == '__main__':
    main()
