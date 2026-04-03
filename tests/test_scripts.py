from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_install_check_script_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'install_check.py')],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'device_info' in result.stdout


def test_make_plots_script_runs_without_results() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'make_plots.py')],
        cwd=ROOT,
        check=True,
    )


def test_inference_benchmark_writes_skipped_rows_without_cuda(tmp_path: Path) -> None:
    output = tmp_path / 'inference.csv'
    subprocess.run(
        [
            sys.executable,
            '-m',
            'mlsys_opt.kernel_optimization.benchmark_attention',
            '--config',
            'configs/workloads.yaml',
            '--mode',
            'compare',
            '--smoke-only',
            '--output',
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )
    with output.open('r', newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert all(row['status'] in {'ok', 'skipped', 'failed', 'validation_failed'} for row in rows)
    assert all(row['config_path'].endswith('configs/workloads.yaml') for row in rows)
    assert all(row['benchmark_seed'] == '17' for row in rows)


def test_distributed_benchmark_writes_skipped_rows_without_cuda(tmp_path: Path) -> None:
    output = tmp_path / 'distributed.csv'
    subprocess.run(
        [
            sys.executable,
            '-m',
            'mlsys_opt.distributed_training.benchmark_distributed',
            '--baseline-config',
            'configs/distributed/baseline.yaml',
            '--tuned-config',
            'configs/distributed/tuned.yaml',
            '--gpu-counts',
            'auto',
            '--output',
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )
    with output.open('r', newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert all(row['status'] in {'ok', 'skipped', 'failed'} for row in rows)


def test_validate_attention_fails_cleanly_without_cuda_or_triton() -> None:
    install_check = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'install_check.py')],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(install_check.stdout)
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'mlsys_opt.kernel_optimization.validate_attention',
            '--batch-size',
            '2',
            '--num-heads',
            '8',
            '--seq-len',
            '128',
            '--head-dim',
            '64',
            '--dtype',
            'fp16',
            '--causal',
            '1',
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if report['device_info']['cuda_available'] and report['device_info']['triton_available']:
        assert result.returncode in {0, 2}
    else:
        assert result.returncode == 2
        assert 'Attention validation could not run:' in result.stderr