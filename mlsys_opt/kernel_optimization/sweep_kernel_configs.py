from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from mlsys_opt.common.benchmarking import benchmark_callable
from mlsys_opt.common.env import require_cuda, triton_available
from mlsys_opt.common.io import write_csv
from mlsys_opt.common.logging_utils import get_logger
from mlsys_opt.common.paths import CONFIGS_DIR
from mlsys_opt.kernel_optimization.baselines.baseline_attention import build_attention_tensors
from mlsys_opt.kernel_optimization.triton_kernels.fused_attention import KernelConfig, triton_fused_attention


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep Triton fused-attention kernel configs.")
    parser.add_argument("--profile", choices=["short", "long"], default="short")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "kernel" / "final_kernel_config.yaml")
    parser.add_argument("--workloads", type=Path, default=CONFIGS_DIR / "workloads.yaml")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=15)
    args = parser.parse_args()

    require_cuda()
    if not triton_available():
        raise RuntimeError("Triton is not importable; cannot sweep fused-attention configs.")

    logger = get_logger("sweep_kernel_configs")
    kernel_doc = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    workload_doc = yaml.safe_load(args.workloads.read_text(encoding="utf-8"))

    all_workloads = workload_doc["workloads"]["standard"] + workload_doc["workloads"]["stretch"]
    if args.profile == "short":
        selected = [w for w in all_workloads if int(w["seq_len"]) <= 512]
    else:
        selected = [w for w in all_workloads if int(w["seq_len"]) >= 1024]

    candidates = [
        KernelConfig(
            block_m=int(item["block_m"]),
            block_n=int(item["block_n"]),
            num_warps=int(item["num_warps"]),
            num_stages=int(item["num_stages"]),
        )
        for item in kernel_doc["defaults"]["candidate_configs"]
    ]

    rows: list[dict[str, Any]] = []
    for workload in selected:
        q, k, v = build_attention_tensors(
            batch_size=int(workload["batch_size"]),
            num_heads=int(workload["num_heads"]),
            seq_len=int(workload["seq_len"]),
            head_dim=int(workload["head_dim"]),
            dtype=str(workload["dtype"]),
            device="cuda",
            seed=17,
        )
        for candidate in candidates:
            logger.info("Sweeping workload=%s config=%s", workload["name"], candidate)
            stats = benchmark_callable(
                lambda: triton_fused_attention(q, k, v, is_causal=bool(workload["causal"]), config=candidate),
                warmup=args.warmup,
                iterations=args.iterations,
                use_cuda_timing=True,
                tokens_processed=q.shape[0] * q.shape[2],
                capture_memory=False,
            )
            rows.append(
                {
                    "workload_name": workload["name"],
                    "seq_len": workload["seq_len"],
                    "batch_size": workload["batch_size"],
                    "num_heads": workload["num_heads"],
                    "head_dim": workload["head_dim"],
                    "dtype": workload["dtype"],
                    "causal": workload["causal"],
                    **candidate.to_dict(),
                    **stats.to_dict(),
                }
            )

    write_csv(args.output, rows)
    logger.info("Wrote %d sweep row(s) to %s", len(rows), args.output)


if __name__ == "__main__":
    main()
