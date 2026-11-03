"""Canary (ENGINEERING.md §11): the owner's real Azure values appear in no tracked file, local
run output or fixture. The values are loaded in memory through settings and never printed;
a failure names only files. Skipped where `.env.azure` does not exist (a fresh clone elsewhere).
"""

from pathlib import Path

import pytest

from app.config import Settings
from app.core.secret_scan import known_values, scan, tracked_files

ROOT = Path(__file__).parents[2]


def test_no_real_azure_value_is_in_any_tracked_file_or_run_output() -> None:
    values = known_values(ROOT / Settings().azure_env_file)
    if not values:
        pytest.skip("no .env.azure next to this checkout")
    files = tracked_files(ROOT)
    for folder in (ROOT / ".arl", ROOT / "runs", ROOT / "results"):
        if folder.is_dir():
            files += [p for p in folder.rglob("*") if p.is_file()]
    leaks = [str(f.path) for f in scan(files, values) if f.kind == "value from .env.azure"]
    assert leaks == [], f"real Azure values found in: {leaks}"
