"""Environment-aware path resolution, YAML config loading, and deterministic seeding."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def resolve_repo_root(start: Path | None = None) -> Path:
    """Walk upwards to find the repository root (identified by pyproject.toml)."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _expand_env_value(value: Any) -> Any:
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)

        return _ENV_PATTERN.sub(_repl, value)
    if isinstance(value, list):
        return [_expand_env_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_env_value(v) for k, v in value.items()}
    return value


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and expand ${ENV_VAR:default} placeholders."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        candidate = resolve_repo_root() / cfg_path
        if candidate.exists():
            cfg_path = candidate
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _expand_env_value(raw)


def detect_runtime_env() -> dict[str, Any]:
    """Return a lightweight summary of local vs. Colab environment and precision defaults."""
    in_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    info: dict[str, Any] = {
        "in_colab": in_colab,
        "cuda_available": False,
        "gpu_name": None,
        "recommended_dtype": "float32",
    }
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["recommended_dtype"] = (
                "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            )
    except ImportError:
        pass
    return info


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
