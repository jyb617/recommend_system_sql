from __future__ import annotations

import sys
from pathlib import Path


def ensure_repo_import_path(repo_root: Path) -> None:
    repo_path = str(repo_root)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

