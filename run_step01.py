#!/usr/bin/env python3
"""Simple Ubuntu terminal entrypoint for Step 1 (Data Preparation & Colab Sharding).

HOW TO RUN IN YOUR UBUNTU TERMINAL (from the repository root):

  1) Quick 30-second test (1,200 images, with 1.3x face cropping):
       python3 run_step01.py --subset fast_debug --face-crop

  2) Main dataset build for Colab Pro (12,000 images, with 1.3x face cropping):
       python3 run_step01.py --subset dev --face-crop

  3) Main dataset build WITHOUT face cropping (12,000 raw 256x256 PNGs):
       python3 run_step01.py --subset dev

  4) Preview what will run without creating files:
       python3 run_step01.py --subset dev --face-crop --dry-run

  5) See all available options:
       python3 run_step01.py --help

Note: If you have not run 'source .venv/bin/activate', this script automatically
uses the project's '.venv/bin/python3' environment so you don't get missing-package errors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _ensure_project_venv() -> None:
    """Re-exec with .venv/bin/python3 automatically if system python3 lacks project packages."""
    try:
        import deepfake_gen  # noqa: F401
        import pandas  # noqa: F401
        return
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parent
    venv_python = repo_root / ".venv" / "bin" / "python3"
    # Compare without following symlinks (.venv/bin/python3 symlinks to /usr/bin/python3).
    if venv_python.is_file() and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
        print(f"[Info] Using project virtual environment: {venv_python}")
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


def main() -> None:
    _ensure_project_venv()
    from deepfake_gen.step01_data_preparation.run_step01_data_preparation_pipeline import (
        main as run_step01_main,
    )

    run_step01_main()


if __name__ == "__main__":
    main()
