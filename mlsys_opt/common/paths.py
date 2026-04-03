from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / 'configs'
DOCS_DIR = REPO_ROOT / 'docs'
BENCHMARKS_DIR = REPO_ROOT / 'benchmarks'
BENCHMARK_RESULTS_DIR = BENCHMARKS_DIR / 'results'
BENCHMARK_PLOTS_DIR = BENCHMARKS_DIR / 'plots'
PROFILING_DIR = REPO_ROOT / 'profiling'


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path
