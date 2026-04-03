from __future__ import annotations

import logging
import sys
from typing import Optional


def get_logger(name: str, rank: Optional[int] = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name if rank is None else f"{name}.rank{rank}")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    prefix = f"[rank={rank}] " if rank is not None else ""
    handler.setFormatter(logging.Formatter(f"%(asctime)s | %(levelname)s | {prefix}%(name)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
