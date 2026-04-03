from __future__ import annotations

from _bootstrap import bootstrap_project_root

bootstrap_project_root()

import matplotlib

matplotlib.use('Agg')

import pandas as pd

from mlsys_opt.common.paths import BENCHMARK_PLOTS_DIR, BENCHMARK_RESULTS_DIR


def _save_bar_plot(df: pd.DataFrame, *, ylabel: str, title: str, output_name: str, subdir: str) -> None:
    if df.empty:
        return
    output = BENCHMARK_PLOTS_DIR / subdir / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    ax = df.plot(kind='bar', figsize=(12, 6))
    fig = ax.get_figure()
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output)
    fig.clf()


def _save_line_plot(df: pd.DataFrame, *, ylabel: str, title: str, output_name: str, subdir: str) -> None:
    if df.empty:
        return
    output = BENCHMARK_PLOTS_DIR / subdir / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    ax = df.plot(marker='o', figsize=(10, 5))
    fig = ax.get_figure()
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output)
    fig.clf()


def maybe_plot_inference() -> None:
    input_path = BENCHMARK_RESULTS_DIR / 'inference' / 'final_inference_results.csv'
    if not input_path.exists():
        return
    df = pd.read_csv(input_path)
    if df.empty or 'implementation' not in df.columns:
        return

    throughput_df = df[df['status'].fillna('ok').isin(['ok', 'validation_failed'])].copy()
    if not throughput_df.empty and 'tokens_per_sec' in throughput_df.columns:
        pivot = throughput_df.pivot_table(
            index='workload_name',
            columns='implementation',
            values='tokens_per_sec',
            aggfunc='first',
        )
        _save_bar_plot(
            pivot,
            ylabel='Tokens / sec',
            title='Inference throughput by workload',
            output_name='tokens_per_sec.png',
            subdir='inference',
        )

    if 'p95_ms' in df.columns:
        pivot = df.pivot_table(index='workload_name', columns='implementation', values='p95_ms', aggfunc='first')
        _save_bar_plot(
            pivot,
            ylabel='P95 latency (ms)',
            title='Inference P95 latency by workload',
            output_name='p95_latency.png',
            subdir='inference',
        )


def maybe_plot_distributed() -> None:
    input_path = BENCHMARK_RESULTS_DIR / 'distributed' / 'final_ddp_results.csv'
    if not input_path.exists():
        return
    df = pd.read_csv(input_path)
    if df.empty:
        return

    ok_df = df[df['status'].fillna('ok') == 'ok'].copy() if 'status' in df.columns else df
    if {'world_size', 'label', 'samples_per_sec'}.issubset(ok_df.columns):
        pivot = ok_df.pivot_table(index='world_size', columns='label', values='samples_per_sec', aggfunc='first')
        _save_line_plot(
            pivot,
            ylabel='Samples / sec',
            title='Distributed throughput',
            output_name='throughput.png',
            subdir='distributed',
        )

    if {'world_size', 'label', 'scaling_efficiency'}.issubset(ok_df.columns):
        pivot = ok_df.pivot_table(index='world_size', columns='label', values='scaling_efficiency', aggfunc='first')
        _save_line_plot(
            pivot,
            ylabel='Scaling efficiency',
            title='Scaling efficiency by GPU count',
            output_name='scaling_efficiency.png',
            subdir='distributed',
        )


def main() -> None:
    maybe_plot_inference()
    maybe_plot_distributed()


if __name__ == '__main__':
    main()
