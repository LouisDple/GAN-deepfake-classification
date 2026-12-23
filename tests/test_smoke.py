"""Fast local CPU smoke tests for the deepfake_gen repository skeleton."""

from __future__ import annotations

import numpy as np

import deepfake_gen
from deepfake_gen.utils.io import (
    detect_runtime_env,
    load_yaml_config,
    resolve_repo_root,
    seed_everything,
)


def test_package_version() -> None:
    assert deepfake_gen.__version__ == "0.1.0"


def test_datasets_config_loads_and_expands_env(monkeypatch) -> None:
    monkeypatch.setenv("DFG_DATA_ROOT", "/content/datasets")
    cfg = load_yaml_config("configs/datasets.yaml")
    assert cfg["paths"]["data_root"] == "/content/datasets"
    assert cfg["hqreenact"]["version"] == "not_upscaled_256"
    assert cfg["hqreenact"]["fake_root"] == "/content/datasets/datasetfake256/not_upscaled"
    assert cfg["hqreenact"]["real_root"] == "/content/datasets/real_256"

    warping_names = [a["name"] for a in cfg["hqreenact"]["attacks"]["warping"]]
    latent_names = [a["name"] for a in cfg["hqreenact"]["attacks"]["latent"]]
    all_attacks = set(warping_names + latent_names)
    assert len(warping_names) == 5
    assert latent_names == ["HyperReenact"]
    assert len(all_attacks) == 6

    assert cfg["hqreenact"]["active_subset"] == "dev"
    subsets = cfg["hqreenact"]["subsets"]
    assert subsets["fast_debug"]["n_fake_per_attack"] == 100
    assert subsets["dev"]["n_fake_per_attack"] == 1000
    assert subsets["dev"]["n_real_per_attack"] == 1000
    assert subsets["full"]["n_fake_per_attack"] is None


def test_cross_generator_protocols_are_disjoint() -> None:
    cfg = load_yaml_config("configs/datasets.yaml")
    all_attacks = {
        a["name"]
        for group in cfg["hqreenact"]["attacks"].values()
        for a in group
    }

    # Nested LOAO: val attack must never equal test attack
    nested = cfg["protocols"]["nested_loao"]["val_attack_per_test"]
    assert set(nested.keys()) == all_attacks
    for test_atk, val_atk in nested.items():
        assert val_atk in all_attacks
        assert val_atk != test_atk

    # 1->5 transfer: val attack must never equal train attack
    one_to_five = cfg["protocols"]["one_to_five"]["default_val_attack"]
    assert set(one_to_five.keys()) == all_attacks
    for train_atk, val_atk in one_to_five.items():
        assert val_atk in all_attacks
        assert val_atk != train_atk

    # Cross-family splits: train, val, and test attack sets must be mutually disjoint
    for name in ("warping_to_latent", "latent_to_warping"):
        split = cfg["protocols"]["cross_family"][name]
        tr, va, te = set(split["train_attacks"]), set(split["val_attacks"]), set(split["test_attacks"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert (tr | va | te) <= all_attacks


def test_repo_root_and_seed_determinism() -> None:
    root = resolve_repo_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / ".agents" / "rules" / "project-rules.md").is_file()

    seed_everything(42)
    a = np.random.rand(5)
    seed_everything(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_runtime_env_detection() -> None:
    env = detect_runtime_env()
    assert {"in_colab", "cuda_available", "gpu_name", "recommended_dtype"} <= env.keys()
    assert env["recommended_dtype"] in {"float32", "float16", "bfloat16"}
