"""Fast CPU unit tests for Step 3 (src/deepfake_gen/step03_gend_training/).

ZERO CUDA and ZERO external weight downloads required locally. When PyTorch is
installed (e.g. Google Colab Pro), additional autograd gradient tests run automatically.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import deepfake_gen.step03_gend_training as step03_pkg
from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    build_subset_manifest,
    save_manifest,
    scan_hqreenact,
)
from deepfake_gen.step03_gend_training.run_step03_gend_training_pipeline import (
    _parse_args as parse_step03_runner_args,
    build_step03_commands,
    main as run_step03_pipeline_main,
)
from deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses import (
    HAS_TORCH,
    GenDLoss,
    compute_alignment_loss_numpy,
    compute_gend_loss_numpy,
    compute_uniformity_loss_numpy,
)
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    DummyCPUGenDModel,
    build_gend_model,
    load_lightweight_checkpoint,
    save_lightweight_checkpoint,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    CosineCyclicLRScheduler,
    main as s03_main,
    resolve_training_precision,
    train_gend_fold,
)
from deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints import (
    main as s04_main,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root

ALL_ATTACKS = [
    ("DaGAN", "warping", "dagan", "DaGAN"),
    ("LIA", "warping", "lia", "LIA"),
    ("MCNet", "warping", "mcnet", "MCNET"),
    ("MRFA", "warping", "mrfa", "MRFA"),
    ("TPSMM", "warping", "tpsmm", "TPSMM"),
    ("HyperReenact", "latent", "hyperreenact", "Hyperreenact"),
]


def _create_tiny_hqreenact_dataset(tmp_path: Path, n_per_attack: int = 8, size: int = 64) -> Path:
    """Create a tiny synthetic HQReenact image tree + zero-leakage manifest CSV on disk."""
    fake_root = tmp_path / "data" / "datasetfake256" / "not_upscaled"
    real_root = tmp_path / "data" / "real_256"
    rng = np.random.default_rng(77)

    next_id = 0
    for _, _, fake_dir, real_dir in ALL_ATTACKS:
        f_dir = fake_root / fake_dir
        r_dir = real_root / real_dir
        f_dir.mkdir(parents=True, exist_ok=True)
        r_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(n_per_attack):
            src = f"{next_id:05d}"
            tgt = f"{next_id + 1:05d}"
            next_id += 2
            # Give fakes slightly different mean intensity so dummy_cpu sees signal.
            arr_f = rng.integers(80, 240, size=(size, size, 3), dtype=np.uint8)
            arr_r = rng.integers(10, 170, size=(size, size, 3), dtype=np.uint8)
            Image.fromarray(arr_f, mode="RGB").save(f_dir / f"{src}_to_{tgt}.png")
            Image.fromarray(arr_r, mode="RGB").save(r_dir / f"{tgt}.png")

    catalog = scan_hqreenact(fake_root=fake_root, real_root=real_root)
    subset_df, _ = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=n_per_attack,
        n_real_per_attack=n_per_attack,
        seed=42,
    )
    manifest_path = tmp_path / "manifest.csv"
    save_manifest(subset_df, manifest_path)
    return manifest_path


# ---------------------------------------------------------------------------
# 1) GenD YAML Configs
# ---------------------------------------------------------------------------


def test_gend_configs_load_and_expand_env(monkeypatch) -> None:
    monkeypatch.setenv("DFG_RUNS_ROOT", "/tmp/custom_runs")

    clip_cfg = load_yaml_config("configs/exp_gend_clip.yaml")
    dino_cfg = load_yaml_config("configs/exp_gend_dino.yaml")

    assert clip_cfg["model"]["backbone"] == "clip_vit_l14"
    assert dino_cfg["model"]["backbone"] == "dinov2_vit_l14"

    for cfg in (clip_cfg, dino_cfg):
        assert cfg["paths"]["runs_root"] == "/tmp/custom_runs"
        assert cfg["paths"]["step03_runs_root"] == "/tmp/custom_runs/step03_gend_training"
        assert cfg["model"]["ablation"] == "full_gend"
        assert cfg["model"]["l2_normalize"] is True
        assert cfg["loss"]["alpha_align"] == pytest.approx(0.1)
        assert cfg["loss"]["beta_uniform"] == pytest.approx(0.5)
        assert cfg["loss"]["uniform_t"] == pytest.approx(2.0)
        tr = cfg["training"]
        assert tr["optimizer"] == "adam"
        assert tr["weight_decay"] == pytest.approx(0.0)
        assert tr["lr_min"] == pytest.approx(1e-5)
        assert tr["lr_max"] == pytest.approx(3e-4)
        assert tr["warmup_epochs"] == 1
        assert tr["decay_epochs"] == 9
        assert tr["cycles"] == 2
        assert tr["effective_batch_size"] == 128


# ---------------------------------------------------------------------------
# 2) Hyperspherical Losses (s01) — Exact Properties & Edge Cases
# ---------------------------------------------------------------------------


def test_gend_hyperspherical_losses_and_edge_cases() -> None:
    # Identical same-class embeddings -> L_align == 0.0
    e1 = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    y1 = np.array([0, 0, 1, 1], dtype=np.int64)
    assert compute_alignment_loss_numpy(e1, y1) == pytest.approx(0.0, abs=1e-6)

    # Spread same-class embeddings -> L_align > 0
    e_spread = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    assert compute_alignment_loss_numpy(e_spread, y1) > 1.0

    # Antipodal embeddings have strictly lower uniformity loss than collapsed embeddings
    e_collapsed = np.ones((4, 3), dtype=np.float32) / np.sqrt(3.0)
    e_antipodal = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32
    )
    u_collapsed = compute_uniformity_loss_numpy(e_collapsed, uniform_t=2.0)
    u_antipodal = compute_uniformity_loss_numpy(e_antipodal, uniform_t=2.0)
    assert u_collapsed == pytest.approx(0.0, abs=1e-6)
    assert u_antipodal < u_collapsed

    # Edge case 1: single-class micro-batch (all fake)
    logits4 = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]], dtype=np.float32)
    y_all_fake = np.ones(4, dtype=np.int64)
    tot, comp = compute_gend_loss_numpy(logits4, e_antipodal, y_all_fake, alpha_align=0.1, beta_uniform=0.5)
    assert np.isfinite(tot)
    assert all(np.isfinite(v) for v in comp.values())

    # Edge case 2: B=2 with 1 real + 1 fake -> zero same-class pairs -> L_align == 0.0, finite L_uniform
    loss_fn = GenDLoss(alpha_align=0.1, beta_uniform=0.5, uniform_t=2.0)
    tot2, comp2 = loss_fn(logits4[:2], e_antipodal[:2], np.array([0, 1], dtype=np.int64))
    assert comp2["align"] == pytest.approx(0.0, abs=1e-7)
    assert np.isfinite(comp2["uniform"]) and np.isfinite(tot2)

    # Edge case 3: B=1 -> both align and uniform == 0.0, finite CE
    tot1, comp1 = loss_fn(logits4[:1], e_antipodal[:1], np.array([1], dtype=np.int64))
    assert comp1["align"] == pytest.approx(0.0, abs=1e-7)
    assert comp1["uniform"] == pytest.approx(0.0, abs=1e-7)
    assert np.isfinite(tot1)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local CPU .venv")
def test_gend_loss_torch_autograd_fp32_stability() -> None:
    import torch

    torch.manual_seed(0)
    logits = torch.randn(8, 2, requires_grad=True)
    raw_z = torch.randn(8, 16, requires_grad=True)
    z = torch.nn.functional.normalize(raw_z, p=2, dim=-1)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)

    loss_fn = GenDLoss(alpha_align=0.1, beta_uniform=0.5, uniform_t=2.0)
    total, comp = loss_fn(logits, z, y)
    assert torch.isfinite(total)
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert raw_z.grad is not None and torch.isfinite(raw_z.grad).all()
    assert comp["total"] == pytest.approx(float(total.detach().item()), rel=1e-5)


# ---------------------------------------------------------------------------
# 3) LayerNorm Classifier & <1 MB Checkpoint Round-Trip (s02)
# ---------------------------------------------------------------------------


def test_gend_classifier_param_budget_and_lightweight_checkpoint(tmp_path: Path) -> None:
    for ablation in ("full_gend", "ln_ce_only"):
        model = build_gend_model("dummy_cpu", ablation=ablation, seed=42)
        assert isinstance(model, DummyCPUGenDModel)
        summary = model.parameter_summary()
        assert 0.01 < summary["trainable_pct"] < 0.10, f"Unexpected trainable_pct={summary['trainable_pct']}"

        x = np.random.default_rng(1).standard_normal((4, 3, 64, 64)).astype(np.float32)
        logits_before, z_before = model.forward(x)
        assert logits_before.shape == (4, 2)
        assert z_before.shape == (4, 1024)
        if ablation == "full_gend":
            norms = np.linalg.norm(z_before, axis=-1)
            assert np.allclose(norms, 1.0, atol=1e-4)

        ckpt_path = tmp_path / f"{ablation}_best.pt"
        save_lightweight_checkpoint(
            ckpt_path,
            model,
            metadata={"backbone": "dummy_cpu", "ablation": ablation, "thr_val": 0.123},
        )
        assert ckpt_path.is_file()
        assert ckpt_path.stat().st_size < 1024 * 1024, "Checkpoint must be strictly < 1 MB!"

        # Restore into a same-frozen-backbone model whose trainable weights were perturbed
        restored = build_gend_model("dummy_cpu", ablation=ablation, seed=42)
        restored.head_weight[:] = 0.0
        restored.head_bias[:] = 0.0
        restored.ln_bias[:] = 0.5
        logits_perturbed, _ = restored.forward(x)
        assert not np.allclose(logits_before, logits_perturbed)

        ckpt = load_lightweight_checkpoint(ckpt_path)
        restored.load_trainable_state_dict(ckpt["trainable_state_dict"])
        logits_after, z_after = restored.forward(x)
        assert np.allclose(logits_before, logits_after, atol=1e-6)
        assert np.allclose(z_before, z_after, atol=1e-6)
        assert ckpt["metadata"]["thr_val"] == pytest.approx(0.123)


# ---------------------------------------------------------------------------
# 4) Cosine Cyclic LR, Trainer Smoke Run, --resume & Evaluation vs Step 2 (s03 + s04)
# ---------------------------------------------------------------------------


def test_cosine_cyclic_lr_schedule_and_precision_resolver() -> None:
    sched = CosineCyclicLRScheduler(lr_min=1e-5, lr_max=3e-4, warmup_epochs=1, decay_epochs=9, cycles=2)
    assert sched.total_epochs == 20
    assert sched.lr_at_epoch(0.0) == pytest.approx(1e-5)
    assert sched.lr_at_epoch(0.5) == pytest.approx(0.5 * (1e-5 + 3e-4))
    assert sched.lr_at_epoch(1.0) == pytest.approx(3e-4)
    assert sched.lr_at_epoch(5.5) == pytest.approx(0.5 * (1e-5 + 3e-4), rel=1e-4)
    assert sched.lr_at_epoch(10.0) == pytest.approx(1e-5)
    # Cycle 2 repeats cleanly
    assert sched.lr_at_epoch(11.0) == pytest.approx(3e-4)
    assert sched.lr_at_epoch(20.0) == pytest.approx(1e-5)

    prec_cpu = resolve_training_precision(device="cpu", requested_dtype="auto", effective_batch_size=128)
    assert prec_cpu["dtype"] == "float32"
    assert prec_cpu["device"] == "cpu"


def test_trainer_dry_run_resume_and_s04_eval_with_step02_comparison(tmp_path: Path) -> None:
    manifest_path = _create_tiny_hqreenact_dataset(tmp_path, n_per_attack=8, size=64)
    step03_runs = tmp_path / "runs" / "step03_gend_training"
    fold_dir = step03_runs / "checkpoints" / "dummy_cpu" / "full_gend" / "cross_family" / "warping_to_latent"

    # 1) Initial --dry-run training (1 epoch, 2 steps)
    summary1 = train_gend_fold(
        manifest_path=manifest_path,
        output_dir=fold_dir,
        backbone="dummy_cpu",
        ablation="full_gend",
        protocol="cross_family",
        fold_name="warping_to_latent",
        epochs=1,
        batch_size=8,
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    assert summary1["epochs_completed"] == 1
    last_pt = fold_dir / "last.pt"
    best_pt = fold_dir / "best_crossgen.pt"
    hist_csv = fold_dir / "history.csv"
    assert last_pt.is_file() and last_pt.stat().st_size < 1024 * 1024
    assert best_pt.is_file() and best_pt.stat().st_size < 1024 * 1024
    assert hist_csv.is_file()
    assert len(pd.read_csv(hist_csv)) == 1

    # 2) --resume for epoch 2 cleanly appends to history.csv
    s03_main(
        [
            "--manifest",
            str(manifest_path),
            "--backbone",
            "dummy_cpu",
            "--ablation",
            "full_gend",
            "--protocol",
            "cross_family",
            "--fold",
            "warping_to_latent",
            "--output-dir",
            str(fold_dir),
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--resume",
            "--dry-run",
            "--max-steps",
            "2",
            "--seed",
            "42",
        ]
    )
    hist_df = pd.read_csv(hist_csv)
    assert len(hist_df) == 2
    assert list(hist_df["epoch"]) == [1, 2]

    # 3) Create a tiny mock Step 2 Ojha CSV to verify side-by-side Table 6 ablation merge in s04
    step02_dir = tmp_path / "runs" / "step02_ojha_baselines" / "results" / "dummy_cpu"
    step02_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "fold_name": "warping_to_latent",
                "classifier": "linear_probe",
                "AUROC": 0.995,
                "AP": 0.996,
                "D_EER_pct": 1.2,
                "Err_pct": 1.5,
                "FPR_pct": 1.0,
                "FNR_pct": 2.0,
            },
            {
                "fold_name": "warping_to_latent",
                "classifier": "cosine_knn_k5",
                "AUROC": 0.997,
                "AP": 0.997,
                "D_EER_pct": 0.8,
                "Err_pct": 1.0,
                "FPR_pct": 1.0,
                "FNR_pct": 1.0,
            },
        ]
    ).to_csv(step02_dir / "ojha_cross_family_results.csv", index=False)

    eval_out = step03_runs / "results" / "dummy_cpu" / "cross_family"
    s04_main(
        [
            "--runs-dir",
            str(step03_runs),
            "--manifest",
            str(manifest_path),
            "--backbone",
            "dummy_cpu",
            "--protocol",
            "cross_family",
            "--degradations",
            "clean,jpeg_q40",
            "--step02-results-dir",
            str(step02_dir.parent),
            "--output-dir",
            str(eval_out),
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--no-plots",
            "--dry-run",
            "--max-batches",
            "2",
            "--seed",
            "42",
        ]
    )
    assert (eval_out / "gend_test_results.csv").is_file()
    assert (eval_out / "gend_degradation_robustness.csv").is_file()
    assert (eval_out / "gend_ablation_comparison.csv").is_file()
    assert (eval_out / "gend_step03_summary.md").is_file()

    deg_df = pd.read_csv(eval_out / "gend_degradation_robustness.csv")
    assert set(deg_df["degradation"]) == {"clean", "jpeg_q40"}

    ablation_df = pd.read_csv(eval_out / "gend_ablation_comparison.csv")
    setups = set(ablation_df["setup"].astype(str))
    assert any("Setup 1" in s for s in setups)
    assert any("Setup 2" in s for s in setups)
    assert any("Setup 4" in s for s in setups)

    summary_md = (eval_out / "gend_step03_summary.md").read_text(encoding="utf-8")
    assert "Step 3" in summary_md
    assert "jpeg_q40" in summary_md


# ---------------------------------------------------------------------------
# 5) Lazy Package Exports, Runner, Root Launcher, -W error Hygiene & Colab Notebook
# ---------------------------------------------------------------------------


def test_step03_lazy_exports_runner_cli_hygiene_and_colab_notebook(tmp_path: Path, capsys) -> None:
    # 1) All lazy exports in __all__ resolve cleanly
    assert len(step03_pkg.__all__) >= 20
    for name in step03_pkg.__all__:
        assert getattr(step03_pkg, name) is not None

    # 2) Runner command ordering (s01 -> s02 -> s03 -> s04) + --skip-train
    args = parse_step03_runner_args(
        [
            "--backbone",
            "clip_vit_l14",
            "--ablation",
            "full_gend",
            "--protocol",
            "cross_family",
            "--folds",
            "warping_to_latent",
            "--subset",
            "dev",
            "--runs-dir",
            str(tmp_path / "step03"),
            "--dry-run",
        ]
    )
    steps, _ = build_step03_commands(args)
    modules = [cmd[2] for _, cmd in steps]
    assert modules == [
        "deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses",
        "deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier",
        "deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer",
        "deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints",
    ]

    args_skip = parse_step03_runner_args(
        [
            "--backbone",
            "clip_vit_l14",
            "--protocol",
            "cross_family",
            "--skip-train",
            "--runs-dir",
            str(tmp_path / "step03"),
            "--dry-run",
        ]
    )
    steps_skip, _ = build_step03_commands(args_skip)
    assert "deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer" not in [
        cmd[2] for _, cmd in steps_skip
    ]

    # 3) Dry-run prints Colab Pro handoff warning cleanly
    run_step03_pipeline_main(
        [
            "--backbone",
            "dummy_cpu",
            "--subset",
            "fast_debug",
            "--protocol",
            "cross_family",
            "--folds",
            "warping_to_latent",
            "--runs-dir",
            str(tmp_path / "step03"),
            "--dry-run",
            "--device",
            "cpu",
            "--max-steps",
            "2",
        ]
    )
    out_text = capsys.readouterr().out
    assert "[DRY RUN]" in out_text
    assert "COLAB PRO HANDOFF" in out_text

    # 4) Zero-warning CLI hygiene (-W error) across all Step 3 modules
    for mod in (
        "deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses",
        "deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier",
        "deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer",
        "deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints",
        "deepfake_gen.step03_gend_training.run_step03_gend_training_pipeline",
    ):
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", mod, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"-W error failed for {mod}:\n{proc.stderr}"

    # 5) Plain /usr/bin/python3 run_step03.py works even without activating .venv
    repo_root = resolve_repo_root()
    sys_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    proc_root = subprocess.run(
        [
            sys_py,
            str(repo_root / "run_step03.py"),
            "--backbone",
            "dummy_cpu",
            "--subset",
            "fast_debug",
            "--dry-run",
            "--device",
            "cpu",
            "--max-steps",
            "2",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_root.returncode == 0, f"run_step03.py failed:\n{proc_root.stderr}"
    assert "STEP 3 PIPELINE" in proc_root.stdout

    # 6) Validate Colab notebook obeys Golden Rule #1 (<= 5 cells), uses data.tar.gz -> /content/
    nb_path = repo_root / "colab" / "03_step03_gend_training.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) <= 5
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "LouisDple/GAN-deepfake-classification" in full_src
    assert "data.tar.gz" in full_src
    assert "--root-dir /content" in full_src
    assert "deepfake_gen.step03_gend_training.run_step03_gend_training_pipeline" in full_src
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            py_lines = [
                line
                for line in cell["source"]
                if not line.lstrip().startswith("!")
                and not line.lstrip().startswith("--")
                and not line.lstrip().startswith("{")
            ]
            ast.parse("".join(py_lines))
