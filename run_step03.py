#!/usr/bin/env python3
"""Simple Ubuntu terminal entrypoint for Step 3 (GenD LayerNorm PEFT Training).

HOW TO RUN IN YOUR UBUNTU TERMINAL (from the repository root):

  1) Instant local CPU preview (no downloads, no GPU, prints ordered commands):
       python3 run_step03.py --backbone dummy_cpu --subset fast_debug --dry-run --device cpu --max-steps 2

  2) Full GenD training on Google Colab Pro (recommended: open colab/03_step03_gend_training.ipynb):
       python3 run_step03.py --backbone clip_vit_l14 --ablation full_gend --protocol cross_family --subset dev --face-crop --resume

  3) GenD Setup 3 ablation (LayerNorm + CE only, without L2 norm / hyperspherical loss):
       python3 run_step03.py --backbone clip_vit_l14 --ablation ln_ce_only --protocol cross_family --subset dev --face-crop --resume

  4) Re-evaluate already-trained <1 MB checkpoints without retraining:
       python3 run_step03.py --backbone clip_vit_l14 --protocol cross_family --subset dev --skip-train

  5) See all available options:
       python3 run_step03.py --help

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
    from deepfake_gen.step03_gend_training.run_step03_gend_training_pipeline import (
        main as run_step03_main,
    )

    run_step03_main()


if __name__ == "__main__":
    main()
