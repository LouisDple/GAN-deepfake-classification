#!/usr/bin/env python3
"""Simple Ubuntu terminal entrypoint for Steps 4 & 5 (Ensembling, Multi-Layer Patch-CAM & Final Scoreboard).

HOW TO RUN IN YOUR UBUNTU TERMINAL (from the repository root):

  1) Instant local CPU preview (prints exact ordered commands, zero GPU):
       python3 run_step04_05.py --dry-run --device cpu

  2) Rebuild the final scoreboard & HQReenact BIOSIG 2026 benchmark locally (~1s, uses synced Drive CSVs):
       python3 run_step04_05.py --skip-gpu-eval

  3) Full GPU execution on Google Colab Pro (recommended: open colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb):
       python3 run_step04_05.py --manifest /content/manifest_colab.csv --root-dir /content --protocol cross_family

  4) See all available options:
       python3 run_step04_05.py --help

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
    from deepfake_gen.step04_05_final_evaluation.run_step04_05_final_evaluation_pipeline import (
        main as run_step04_05_main,
    )

    run_step04_05_main()


if __name__ == "__main__":
    main()
