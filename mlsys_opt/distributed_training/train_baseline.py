from __future__ import annotations

from mlsys_opt.distributed_training.train_common import build_parser, run_training


def main() -> None:
    args = build_parser().parse_args()
    run_training(args.config, tuned=False)


if __name__ == "__main__":
    main()
