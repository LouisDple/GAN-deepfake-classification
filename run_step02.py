#!/usr/bin/env python3
"""Simple Ubuntu terminal entrypoint for Step 2 (Ojha Frozen ViT-L/14 Baselines).

HOW TO RUN IN YOUR UBUNTU TERMINAL (from the repository root):

  1) Instant local CPU preview (no downloads, no GPU, prints ordered commands):
       python3 run_step02.py --backbones dummy_cpu --subset fast_debug --dry-run

  2) Local CPU end-to-end smoke run using dummy_cpu (zero downloads):
       python3 run_step02.py --backbones dummy_cpu --subset fast_debug --degradations clean jpeg_q40 --device cpu --no-plots

  3) Local CPU re-evaluation on cached .npy features synced back from Colab Pro:
       python3 run_step02.py --subset dev --skip-extract

  4) Full GPU run on Google Colab Pro (recommended: open colab/02_step02_ojha_baselines_no_tar.ipynb):
       python3 run_step02.py --subset dev --backbones clip_vit_l14 dinov2_vit_l14

  5) See all available options:
       python3 run_step02.py --help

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
    from deepfake_gen.step02_ojha_baselines.run_step02_ojha_baselines_pipeline import (
        main as run_step02_main,
    )

    run_step02_main()


if __name__ == "__main__":
    main()
