"""Tests for Phase 9: UPX packing robustness experiment script runs or skips cleanly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "packing_experiment.py"


def test_packing_experiment_runs_or_skips_cleanly(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--source-dir", str(tmp_path), "--limit", "5"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed: {proc.stderr}"
    report = Path(__file__).resolve().parent.parent / "reports" / "packing_experiment.md"
    assert report.exists()
