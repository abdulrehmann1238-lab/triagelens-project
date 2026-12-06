"""Cross-platform task runner for TriageLens (Windows/Linux/macOS equivalent of Makefile).

Usage:
    python tasks.py setup
    python tasks.py train
    python tasks.py evaluate
    python tasks.py test
    python tasks.py app
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> int:
    """Execute a subprocess command in the project root."""
    print(f"> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python tasks.py [setup|train|evaluate|test|app|info]")
        return 1

    task = sys.argv[1].lower()
    py = sys.executable

    if task == "setup":
        code = _run([py, "-m", "pip", "install", "-r", "requirements.txt"])
        if code != 0:
            return code
        return _run([py, "-m", "pip", "install", "-e", "."])
    if task == "train":
        return _run([py, "-m", "triagelens.cli", "train"])
    if task == "evaluate":
        return _run([py, "-m", "triagelens.cli", "evaluate"])
    if task == "test":
        return _run([py, "-m", "pytest", "-q"])
    if task == "app":
        return _run([py, "-m", "streamlit", "run", "src/triagelens/app/streamlit_app.py"])
    if task == "info":
        return _run([py, "-m", "triagelens.cli", "info"])

    print(f"Unknown task: {task}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
