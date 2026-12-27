#!/usr/bin/env python3
"""Simple root launcher for Step 6 — Controlled Ablations, BIOSIG Classifiers & Tier 5 External Eval.

Examples (after activating `.venv`):
  1) Preview ordered Step 6 pipeline commands on local CPU:
       python3 run_step06.py --dry-run --device cpu

  2) Run CPU-only BIOSIG-exact RBF-SVC/RF-1000T + Post-Hoc Calibration + Report locally (< 1 min!):
       python3 run_step06.py --cpu-only

  3) Full GPU execution on Google Colab Pro (recommended: open colab/05_step06_ablations_and_external_benchmark.ipynb):
       python3 run_step06.py --manifest /content/manifest_colab.csv --root-dir /content --external-dir /content/external_df40
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepfake_gen.step06_ablations_and_external_eval.run_step06_pipeline import main

if __name__ == "__main__":
    main()
