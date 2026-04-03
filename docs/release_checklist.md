# Release Checklist

## Hardening gates

- All direct-entry scripts run from repo root without requiring editable-install path magic.
- `pytest` passes in a CPU-only environment.
- `scripts/install_check.py` prints a clear environment summary and exits cleanly on CPU-only machines.
- `ddp_smoke_test` works with NCCL when CUDA is present and with Gloo when CUDA is absent.
- Distributed benchmark orchestration records failed or skipped runs explicitly instead of dropping them.
- Output directories are created automatically before CSV, JSON, or plot writes.
- Relative config and result paths resolve against the repository root.
- Benchmarks preserve baseline-vs-optimized separation and write artifact files instead of only console logs.
- README command order matches the actual entry points and expected runtime behavior.

## Reviewer notes

This repo intentionally keeps the Triton fused-attention path scoped to realistic forward-only interview-grade workloads. It does not overclaim generality, and it records unsupported or unavailable runtime paths clearly.
