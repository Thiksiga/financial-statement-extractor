"""Where the repository's data folders are, independent of the current working directory.

The package lives at <repo>/src/fsx, so the repository root is two levels up. Set FSX_HOME to point
elsewhere (for example when the package is installed into site-packages rather than editable).
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("FSX_HOME") or Path(__file__).resolve().parents[2])
DB_DIR = REPO_ROOT / "db"
EXAMPLES_DIR = REPO_ROOT / "examples"
RESULTS_DIR = REPO_ROOT / "results"
TEMPLATES_DB = DB_DIR / "templates.db"
