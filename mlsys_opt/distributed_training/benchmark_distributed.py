from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from mlsys_opt.common.io import ensure_dir, write_csv
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import resolve_repo_path


def _summary_path(config_path: Path, gpu_count: int) -> Path:
    payload = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    run_name = payload['run']['run_name']
    output_dir = resolve_repo_path(payload['run']['summary_output_dir'])
    return output_dir / f'{run_name}_{gpu_count}gpu_summary.json'


def parse_gpu_counts(raw: str, visible_gpus: int) -> list[int]:
    if raw.strip().lower() == 'auto':
        candidates = [1, 2, 4]
        if visible_gpus <= 0:
            return []
        return [count for count in candidates if count <= visible_gpus]
    parsed = sorted({int(item.strip()) for item in raw.split(',') if item.strip()})
    if any(item <= 0 for item in parsed):
        raise ValueError('All gpu-count values must be positive integers.')
    return parsed


def run_subprocess(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True)


def _launcher_prefix(binary_override: str | None) -> list[str]:
    if binary_override:
        return [binary_override]
    return [sys.executable, '-m', 'torch.distributed.run']


def _failure_row(*, label: str, gpu_count: int, error: str, status: str = 'failed') -> dict[str, Any]:
    return {
        'label': label,
        'mode_label': label,
        'requested_gpu_count': gpu_count,
        'world_size': gpu_count,
        'status': status,
        'error': error,
        'rank': 0,
        'device': '',
        'backend': '',
        'steps': '',
        'warmup_steps': '',
        'grad_accum_steps': '',
        'mean_step_time_ms': '',
        'median_step_time_ms': '',
        'p95_step_time_ms': '',
        'samples_per_sec': '',
        'tokens_per_sec': '',
        'final_loss': '',
        'bucket_cap_mb': '',
        'gradient_as_bucket_view': '',
        'static_graph': '',
        'amp_dtype': '',
        'micro_batch_size': '',
        'seq_len': '',
        'vocab_size': '',
        'model_embed_dim': '',
        'model_layers': '',
        'scaling_efficiency': '',
        'run_name': '',
    }


def _tail_text(raw: str, max_lines: int = 20) -> str:
    lines = [line for line in raw.strip().splitlines() if line.strip()]
    if not lines:
        return ''
    return '\n'.join(lines[-max_lines:])


def main() -> None:
    parser = argparse.ArgumentParser(description='Orchestrate baseline and tuned DDP benchmark runs.')
    parser.add_argument('--baseline-config', type=Path, required=True)
    parser.add_argument('--tuned-config', type=Path, required=True)
    parser.add_argument('--gpu-counts', type=str, default='auto')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--torchrun-bin', type=str, default=None, help='Optional override for the torchrun binary.')
    parser.add_argument('--strict', action='store_true', help='Exit on the first failed distributed run.')
    args = parser.parse_args()

    logger = get_logger('benchmark_distributed')
    output_path = resolve_repo_path(args.output)
    ensure_dir(output_path.parent)

    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    requested_counts = parse_gpu_counts(args.gpu_counts, visible_gpus)

    summaries: list[dict[str, Any]] = []
    if visible_gpus <= 0:
        error = (
            'CUDA is not available. Distributed benchmark configs in this repo target NCCL on one or more GPUs. '
            'Use `python -m torch.distributed.run --standalone --nproc-per-node=2 -m '
            'mlsys_opt.distributed_training.ddp_smoke_test` for a CPU/Gloo connectivity check instead.'
        )
        logger.warning(error)
        for label in ['baseline', 'tuned']:
            for gpu_count in requested_counts or [1]:
                summaries.append(_failure_row(label=label, gpu_count=gpu_count, error=error, status='skipped'))
        write_csv(output_path, summaries)
        logger.info('Wrote distributed benchmark summary with skipped rows to %s', output_path)
        return

    launcher_prefix = _launcher_prefix(args.torchrun_bin)

    for config_path, label in [(args.baseline_config, 'baseline'), (args.tuned_config, 'tuned')]:
        config_path = resolve_repo_path(config_path)
        for gpu_count in requested_counts:
            if gpu_count > visible_gpus:
                message = f'Requested gpu_count={gpu_count}, but only {visible_gpus} visible CUDA device(s) were detected.'
                logger.warning(message)
                summaries.append(_failure_row(label=label, gpu_count=gpu_count, error=message, status='skipped'))
                continue

            summary_path = _summary_path(config_path, gpu_count)
            if summary_path.exists():
                summary_path.unlink()

            command = [
                *launcher_prefix,
                '--standalone',
                f'--nproc-per-node={gpu_count}',
                '-m',
                f'mlsys_opt.distributed_training.train_{label}',
                '--config',
                str(config_path),
            ]
            logger.info('Launching %s', ' '.join(command))
            try:
                completed = run_subprocess(command)
                if completed.stdout.strip():
                    logger.debug('Subprocess stdout tail:\n%s', _tail_text(completed.stdout))
                if completed.stderr.strip():
                    logger.debug('Subprocess stderr tail:\n%s', _tail_text(completed.stderr))
                if not summary_path.exists():
                    raise FileNotFoundError(
                        f'Expected summary file {summary_path} was not produced by the training script.'
                    )
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                if int(summary['world_size']) != gpu_count:
                    raise RuntimeError(
                        f'Summary world_size={summary["world_size"]} did not match requested gpu_count={gpu_count}.'
                    )
                summary['label'] = label
                summary['requested_gpu_count'] = gpu_count
                summaries.append(summary)
            except Exception as exc:
                error_details = str(exc)
                if isinstance(exc, subprocess.CalledProcessError):
                    stderr_tail = _tail_text(exc.stderr or '')
                    stdout_tail = _tail_text(exc.stdout or '')
                    joined = '\n'.join(part for part in [stderr_tail, stdout_tail] if part)
                    if joined:
                        error_details = f'{exc}; subprocess output tail:\n{joined}'
                logger.exception('Distributed run failed for label=%s gpu_count=%d', label, gpu_count)
                summaries.append(_failure_row(label=label, gpu_count=gpu_count, error=error_details, status='failed'))
                if args.strict:
                    write_csv(output_path, summaries)
                    raise

    ok_rows = [row for row in summaries if row.get('status') == 'ok']
    one_gpu_baseline = next((row for row in ok_rows if row.get('label') == 'baseline' and row.get('world_size') == 1), None)
    baseline_throughput = float(one_gpu_baseline['samples_per_sec']) if one_gpu_baseline else None

    for row in summaries:
        if baseline_throughput is not None and row.get('status') == 'ok':
            row['scaling_efficiency'] = float(row['samples_per_sec']) / baseline_throughput / float(row['world_size'])
        else:
            row['scaling_efficiency'] = row.get('scaling_efficiency', '')

    write_csv(output_path, summaries)
    logger.info('Wrote aggregated distributed results to %s', output_path)


if __name__ == '__main__':
    main()
