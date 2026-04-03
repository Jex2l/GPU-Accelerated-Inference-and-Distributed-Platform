from __future__ import annotations

import argparse
import contextlib
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from mlsys_opt.common.io import ensure_dir, write_json
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import resolve_repo_path
from mlsys_opt.common.seed import set_seed
from mlsys_opt.common.validation import validate_positive_ints
from mlsys_opt.distributed_training.ddp_utils import (
    all_reduce_mean,
    barrier_if_distributed,
    cleanup_distributed,
    setup_distributed,
)
from mlsys_opt.distributed_training.models.gpt_like import GPTLikeConfig, GPTLikeLM
from mlsys_opt.distributed_training.synthetic_data import synthetic_language_batch


@dataclass
class TrainSummary:
    run_name: str
    config_path: str
    seed: int
    mode_label: str
    status: str
    error: str
    world_size: int
    rank: int
    device: str
    backend: str
    steps: int
    warmup_steps: int
    grad_accum_steps: int
    mean_step_time_ms: float
    median_step_time_ms: float
    p95_step_time_ms: float
    samples_per_sec: float
    tokens_per_sec: float
    final_loss: float
    bucket_cap_mb: float | None
    gradient_as_bucket_view: bool
    static_graph: bool
    amp_dtype: str
    micro_batch_size: int
    seq_len: int
    vocab_size: int
    model_embed_dim: int
    model_layers: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError('Cannot compute percentile of empty values.')
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    w = pos - lo
    return values[lo] * (1 - w) + values[hi] * w


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'Expected a mapping in config file {path}, got {type(payload).__name__}.')
    return payload


def validate_training_config(cfg: dict[str, Any]) -> None:
    for top_key in ['run', 'model', 'optimizer', 'data']:
        if top_key not in cfg:
            raise KeyError(f'Missing top-level config section: {top_key}')

    run_cfg = cfg['run']
    if 'ddp' not in run_cfg:
        raise KeyError('Missing run.ddp config section.')
    ddp_cfg = run_cfg['ddp']
    model_cfg = cfg['model']
    data_cfg = cfg['data']
    optim_cfg = cfg['optimizer']

    validate_positive_ints([
        ('steps', int(run_cfg['steps'])),
        ('grad_accum_steps', int(run_cfg['grad_accum_steps'])),
        ('log_every', int(run_cfg['log_every'])),
        ('micro_batch_size', int(data_cfg['micro_batch_size'])),
        ('vocab_size', int(model_cfg['vocab_size'])),
        ('seq_len', int(model_cfg['seq_len'])),
        ('embed_dim', int(model_cfg['embed_dim'])),
        ('num_heads', int(model_cfg['num_heads'])),
        ('num_layers', int(model_cfg['num_layers'])),
    ])

    if int(run_cfg['warmup_steps']) < 0:
        raise ValueError('warmup_steps must be >= 0.')
    if int(run_cfg['warmup_steps']) >= int(run_cfg['steps']):
        raise ValueError('warmup_steps must be strictly smaller than steps.')
    if str(run_cfg['amp_dtype']).lower() not in {'fp16', 'bf16', 'fp32', 'none'}:
        raise ValueError("amp_dtype must be one of {'fp16', 'bf16', 'fp32', 'none'}.")
    if str(ddp_cfg['backend']).lower() not in {'nccl', 'gloo'}:
        raise ValueError("ddp.backend must be 'nccl' or 'gloo'.")
    if ddp_cfg['bucket_cap_mb'] is not None and float(ddp_cfg['bucket_cap_mb']) <= 0:
        raise ValueError('bucket_cap_mb must be > 0 when provided.')
    if float(optim_cfg['lr']) <= 0:
        raise ValueError('optimizer.lr must be > 0.')

    GPTLikeConfig(**model_cfg)


def autocast_context(device: torch.device, amp_dtype: str):
    if device.type != 'cuda':
        return contextlib.nullcontext()
    if amp_dtype == 'fp16':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    if amp_dtype == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _ddp_kwargs(ddp_cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'gradient_as_bucket_view': bool(ddp_cfg['gradient_as_bucket_view']),
        'static_graph': bool(ddp_cfg['static_graph']),
        'find_unused_parameters': bool(ddp_cfg['find_unused_parameters']),
    }
    if ddp_cfg['bucket_cap_mb'] is not None:
        kwargs['bucket_cap_mb'] = float(ddp_cfg['bucket_cap_mb'])
    return kwargs


def run_training(config_path: Path, *, tuned: bool) -> TrainSummary:
    config_path = resolve_repo_path(config_path)
    cfg = load_config(config_path)
    validate_training_config(cfg)

    run_cfg = cfg['run']
    ddp_cfg = run_cfg['ddp']
    model_cfg = GPTLikeConfig(**cfg['model'])
    data_cfg = cfg['data']
    optim_cfg = cfg['optimizer']
    mode_label = 'tuned' if tuned else 'baseline'

    ctx = None
    try:
        ctx = setup_distributed(backend=str(ddp_cfg['backend']).lower())
        logger = get_logger('train', rank=ctx.rank)
        seed = int(run_cfg['seed'])
        set_seed(seed + ctx.rank)

        if ctx.rank == 0:
            logger.info(
                'Starting %s run with config=%s seed=%d backend=%s world_size=%d device=%s micro_batch=%d seq_len=%d steps=%d warmup=%d grad_accum=%d',
                mode_label,
                config_path,
                seed,
                str(ddp_cfg['backend']).lower(),
                ctx.world_size,
                ctx.device,
                int(data_cfg['micro_batch_size']),
                model_cfg.seq_len,
                int(run_cfg['steps']),
                int(run_cfg['warmup_steps']),
                int(run_cfg['grad_accum_steps']),
            )

        model = GPTLikeLM(model_cfg).to(ctx.device)
        if ctx.is_distributed:
            model = DDP(
                model,
                device_ids=[ctx.local_rank] if ctx.device.type == 'cuda' else None,
                **_ddp_kwargs(ddp_cfg),
            )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(optim_cfg['lr']),
            betas=tuple(optim_cfg['betas']),
            weight_decay=float(optim_cfg['weight_decay']),
        )

        requested_amp_dtype = str(run_cfg['amp_dtype']).lower()
        if requested_amp_dtype == 'none':
            amp_dtype = 'fp32'
        elif ctx.device.type != 'cuda' and requested_amp_dtype == 'fp16':
            amp_dtype = 'fp32'
        else:
            amp_dtype = requested_amp_dtype

        use_scaler = ctx.device.type == 'cuda' and amp_dtype == 'fp16'
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
        micro_batch_size = int(data_cfg['micro_batch_size'])
        steps = int(run_cfg['steps'])
        warmup_steps = int(run_cfg['warmup_steps'])
        grad_accum_steps = int(run_cfg['grad_accum_steps'])
        log_every = int(run_cfg['log_every'])
        detect_anomaly = bool(run_cfg.get('detect_anomaly', False))

        step_times_ms: list[float] = []
        final_loss_value = 0.0

        anomaly_context = torch.autograd.detect_anomaly() if detect_anomaly else contextlib.nullcontext()
        with anomaly_context:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                if ctx.device.type == 'cuda':
                    torch.cuda.synchronize()

                step_start = time.perf_counter()
                loss_value = None

                for micro_step in range(grad_accum_steps):
                    input_ids, targets = synthetic_language_batch(
                        batch_size=micro_batch_size,
                        seq_len=model_cfg.seq_len,
                        vocab_size=model_cfg.vocab_size,
                        device=ctx.device,
                        seed=seed + ctx.rank * 1000,
                        step=step * grad_accum_steps + micro_step,
                    )
                    with autocast_context(ctx.device, amp_dtype):
                        logits = model(input_ids)
                        loss = F.cross_entropy(
                            logits.reshape(-1, model_cfg.vocab_size),
                            targets.reshape(-1),
                        ) / grad_accum_steps

                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    loss_value = loss.detach()

                if float(optim_cfg['grad_clip_norm']) > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(optim_cfg['grad_clip_norm']))

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                if ctx.device.type == 'cuda':
                    torch.cuda.synchronize()
                step_end = time.perf_counter()
                step_ms = (step_end - step_start) * 1000.0

                if loss_value is None:
                    raise RuntimeError('Loss was never computed in the training loop.')
                mean_loss = all_reduce_mean(loss_value.float()).item()
                final_loss_value = mean_loss

                if step >= warmup_steps:
                    step_times_ms.append(step_ms)

                if ctx.rank == 0 and ((step + 1) % log_every == 0 or step == steps - 1):
                    logger.info(
                        'mode=%s step=%d/%d loss=%.4f step_ms=%.3f device=%s world_size=%d',
                        mode_label,
                        step + 1,
                        steps,
                        mean_loss,
                        step_ms,
                        ctx.device,
                        ctx.world_size,
                    )

        if not step_times_ms:
            raise RuntimeError('No timed steps were collected. Increase steps or reduce warmup_steps.')

        mean_step_ms = sum(step_times_ms) / len(step_times_ms)
        median_step_ms = statistics.median(step_times_ms)
        p95_step_ms = _percentile(step_times_ms, 0.95)
        effective_global_batch = micro_batch_size * ctx.world_size * grad_accum_steps
        samples_per_sec = effective_global_batch / (mean_step_ms / 1000.0)
        tokens_per_sec = (effective_global_batch * model_cfg.seq_len) / (mean_step_ms / 1000.0)

        summary = TrainSummary(
            run_name=str(run_cfg['run_name']),
            config_path=str(config_path),
            seed=seed,
            mode_label=mode_label,
            status='ok',
            error='',
            world_size=ctx.world_size,
            rank=ctx.rank,
            device=str(ctx.device),
            backend=str(ddp_cfg['backend']).lower(),
            steps=steps,
            warmup_steps=warmup_steps,
            grad_accum_steps=grad_accum_steps,
            mean_step_time_ms=mean_step_ms,
            median_step_time_ms=median_step_ms,
            p95_step_time_ms=p95_step_ms,
            samples_per_sec=samples_per_sec,
            tokens_per_sec=tokens_per_sec,
            final_loss=final_loss_value,
            bucket_cap_mb=ddp_cfg['bucket_cap_mb'],
            gradient_as_bucket_view=bool(ddp_cfg['gradient_as_bucket_view']),
            static_graph=bool(ddp_cfg['static_graph']),
            amp_dtype=amp_dtype,
            micro_batch_size=micro_batch_size,
            seq_len=model_cfg.seq_len,
            vocab_size=model_cfg.vocab_size,
            model_embed_dim=model_cfg.embed_dim,
            model_layers=model_cfg.num_layers,
        )

        barrier_if_distributed()
        if ctx.rank == 0:
            output_dir = ensure_dir(resolve_repo_path(run_cfg['summary_output_dir']))
            summary_path = output_dir / f"{run_cfg['run_name']}_{ctx.world_size}gpu_summary.json"
            write_json(summary_path, summary.to_dict())
            logger.info('Wrote summary to %s', summary_path)

        return summary
    finally:
        if ctx is not None:
            cleanup_distributed()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run GPT-like training benchmark.')
    parser.add_argument('--config', type=Path, required=True)
    return parser