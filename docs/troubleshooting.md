# Troubleshooting

## `ModuleNotFoundError: No module named mlsys_opt`

Run commands from the repository root. The `scripts/` entrypoints now bootstrap the repo path automatically, but module commands still assume you are at the repo root or have installed the package with `pip install -e .`.

## `CUDA is not available`

The Triton validation path and the full distributed benchmark path both require a CUDA-capable PyTorch install. Use `python scripts/install_check.py` first to confirm visibility. If you are only validating structure on a laptop or CI runner, use `pytest` and the `ddp_smoke_test` path.

## Triton import failures

The benchmark harness records Triton rows as skipped when Triton is unavailable. Install Triton only on the target Linux/CUDA environment where you actually intend to benchmark the fused-attention kernel.

## Distributed benchmark skipped rows

If the distributed CSV contains skipped rows, the machine likely has too few visible GPUs for the requested world size or no CUDA at all. Use `--gpu-counts auto` to avoid asking for GPU counts that the host cannot satisfy.

## DDP hangs or crashes

Run the smoke test first:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m mlsys_opt.distributed_training.ddp_smoke_test
```

If that fails, do not trust benchmark numbers yet. Fix process-launch or device-visibility issues first.

## Plot generation produced nothing

Plot generation only writes images when the expected CSV files exist and contain the relevant columns. Run the benchmark commands first, then re-run `python scripts/make_plots.py`.
