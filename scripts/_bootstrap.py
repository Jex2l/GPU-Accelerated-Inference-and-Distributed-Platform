from __future__ import annotations

import sys
from pathlib import Path


def bootstrap_project_root() -> Path:
    """Add the repository root to sys.path for direct script execution.

    This keeps commands like ``python scripts/install_check.py`` working
    from the repository root without requiring an editable install first.
    """
    root = Path(__file__).resolve().parents[1]
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root
