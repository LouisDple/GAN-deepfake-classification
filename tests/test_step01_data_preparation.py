"""Fast CPU unit tests for Step 1 (src/deepfake_gen/step01_data_preparation/).

Verifies:
  1. Exact preset counts (fast_debug = 1,200, dev = 12,000, full = all catalog rows) & determinism.
  2. Zero FFHQ source (XXXXX) and target (YYYYY) identity leakage across train/val/test (including
     transitive multi-hop chains) and strict leakage rejection.
  3. Mutually disjoint cross-generator protocol folds & masks (one_to_five, nested_loao, cross_family).
  4. Statistical representativeness check (balance, per-attack counts, luminance/contrast/lap_var/hf_ratio).
  5. Optional FFHQ paired train mode (train fakes only, val/test untouched) & PairedBatchSampler.
  6. Aligned 1.3x face crop (224x224 PNG) + uncompressed .tar shard pack/unpack round-trip.
  7. GenD training augmentations & Sec. 4.6 evaluation degradation suite (blur, JPEG, resize 224/112/64).
  8. Ordered Step 1 orchestrator (run_step01_data_preparation_pipeline.py) command ordering & execution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from deepfake_gen.step01_data_preparation.run_step01_data_preparation_pipeline import (
    _parse_args as parse_runner_args,
    build_step01_commands,
    main as run_step01_main,
)
from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    MANIFEST_COLUMNS,
    apply_protocol_fold,
    assign_subject_splits,
    build_paired_train_manifest,
    build_subset_manifest,
    check_subset_representativeness,
    format_representativeness_report,
    get_attack_eval_mask,
    get_fold_masks,
    get_protocol_folds,
    load_manifest,
    save_manifest,
    scan_hqreenact,
    verify_zero_subject_leakage,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    GaussianBlurDegradation,
    JPEGDegradation,
    RandomAffine,
    RandomColorJitter,
    RandomGaussianBlur,
    RandomHorizontalFlip,
    RandomJPEGCompression,
    ResizeDegradation,
    ToNormalizedArray,
    build_eval_degradation_suite,
    build_train_augmentations,
    get_eval_degradation,
)
from deepfake_gen.step01_data_preparation.s03_face_crop_and_pack_colab_tar_shards import (
    crop_face_image,
    expand_face_bbox,
    pack_subset_to_tar_shards,
    unpack_tar_shards,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
    PairedBatchSampler,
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


def _make_synthetic_catalog(n_per_attack: int = 1200) -> pd.DataFrame:
    """Build an in-memory HQReenact-like catalog (fast, no disk I/O) with realistic ID structure."""
    rows = []
    next_id = 0
    for attack, family, fake_dir, real_dir in ALL_ATTACKS:
        for _ in range(n_per_attack):
            src = f"{next_id:05d}"
            tgt = f"{next_id + 1:05d}"
            next_id += 2
            rows.append(
                {
                    "path": f"data/datasetfake256/not_upscaled/{fake_dir}/{src}_to_{tgt}.png",
                    "label": 1,
                    "attack": attack,
                    "family": family,
                    "source_id": src,
                    "target_id": tgt,
                    "subject_group": "",
                    "split": "",
                    "pair_id": "",
                    "is_paired_real": False,
                    "paired_real_path": "",
                }
            )
            rows.append(
                {
                    "path": f"data/real_256/{real_dir}/{tgt}.png",
                    "label": 0,
                    "attack": attack,
                    "family": family,
                    "source_id": "",
                    "target_id": tgt,
                    "subject_group": "",
                    "split": "",
                    "pair_id": "",
                    "is_paired_real": False,
                    "paired_real_path": "",
                }
            )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _create_tiny_hqreenact_on_disk(
    tmp_path: Path, n_per_attack: int = 20, size: int = 64
) -> tuple[Path, Path, Path]:
    """Create a tiny real-PNG HQReenact tree + matching FFHQ dir on disk for end-to-end tests."""
    fake_root = tmp_path / "datasetfake256" / "not_upscaled"
    real_root = tmp_path / "real_256"
    ffhq_root = tmp_path / "ffhq_256"
    ffhq_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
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
            arr_f = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
            arr_r = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
            arr_p = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
            Image.fromarray(arr_f, mode="RGB").save(f_dir / f"{src}_to_{tgt}.png")
            Image.fromarray(arr_r, mode="RGB").save(r_dir / f"{tgt}.png")
            Image.fromarray(arr_p, mode="RGB").save(ffhq_root / f"{src}.png")
    return fake_root, real_root, ffhq_root


def _lap_var(img: Image.Image) -> float:
    a = np.asarray(img.convert("L"), dtype=np.float64)
    lap = -4.0 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    return float(lap.var())


# ---------------------------------------------------------------------------
# 1) Exact Preset Counts (fast_debug / dev / full) & Determinism
# ---------------------------------------------------------------------------


def test_exact_preset_counts_fast_debug_dev_full() -> None:
    catalog = _make_synthetic_catalog(n_per_attack=1200)  # 14,400 images total

    fast_df, _ = build_subset_manifest(subset="fast_debug", catalog=catalog, seed=42)
    assert len(fast_df) == 1200
    assert (fast_df["split"] == "train").sum() == 840
    assert (fast_df["split"] == "val").sum() == 180
    assert (fast_df["split"] == "test").sum() == 180
    for atk, _, _, _ in ALL_ATTACKS:
        sub = fast_df[fast_df["attack"] == atk]
        assert (sub["label"] == 1).sum() == 100
        assert (sub["label"] == 0).sum() == 100
        assert ((sub["label"] == 1) & (sub["split"] == "train")).sum() == 70
        assert ((sub["label"] == 1) & (sub["split"] == "val")).sum() == 15
        assert ((sub["label"] == 1) & (sub["split"] == "test")).sum() == 15
    verify_zero_subject_leakage(fast_df)

    dev_df, _ = build_subset_manifest(subset="dev", catalog=catalog, seed=42)
    assert len(dev_df) == 12000
    assert (dev_df["split"] == "train").sum() == 8400
    assert (dev_df["split"] == "val").sum() == 1800
    assert (dev_df["split"] == "test").sum() == 1800
    for atk, _, _, _ in ALL_ATTACKS:
        sub = dev_df[dev_df["attack"] == atk]
        assert (sub["label"] == 1).sum() == 1000
        assert (sub["label"] == 0).sum() == 1000
        assert ((sub["label"] == 1) & (sub["split"] == "train")).sum() == 700
        assert ((sub["label"] == 1) & (sub["split"] == "val")).sum() == 150
        assert ((sub["label"] == 1) & (sub["split"] == "test")).sum() == 150
    verify_zero_subject_leakage(dev_df)

    full_df, _ = build_subset_manifest(subset="full", catalog=catalog, seed=42)
    assert len(full_df) == len(catalog) == 14400
    verify_zero_subject_leakage(full_df)

    dev_df_repeat, _ = build_subset_manifest(subset="dev", catalog=catalog, seed=42)
    pd.testing.assert_frame_equal(dev_df, dev_df_repeat)


def test_csv_roundtrip_preserves_zero_padded_ids(tmp_path: Path) -> None:
    catalog = _make_synthetic_catalog(n_per_attack=120)
    fast_df, _ = build_subset_manifest(subset="fast_debug", catalog=catalog, seed=42)
    csv_path = save_manifest(fast_df, tmp_path / "manifest.csv")
    reloaded = load_manifest(csv_path)
    assert len(reloaded) == len(fast_df)
    fake_sources = reloaded[reloaded["label"] == 1]["source_id"]
    assert fake_sources.str.len().eq(5).all()
    assert reloaded[reloaded["label"] == 0]["source_id"].eq("").all()
    verify_zero_subject_leakage(reloaded)


# ---------------------------------------------------------------------------
# 2) Zero Source & Target Identity Leakage Across Splits (Transitive Chains)
# ---------------------------------------------------------------------------


def test_zero_leakage_transitive_source_and_target_components() -> None:
    rows = [
        {
            "path": "fake/dagan/00001_to_00002.png",
            "label": 1,
            "attack": "DaGAN",
            "family": "warping",
            "source_id": "00001",
            "target_id": "00002",
            "subject_group": "",
            "split": "",
            "pair_id": "",
            "is_paired_real": False,
            "paired_real_path": "",
        },
        {
            "path": "fake/lia/00001_to_00003.png",
            "label": 1,
            "attack": "LIA",
            "family": "warping",
            "source_id": "00001",
            "target_id": "00003",
            "subject_group": "",
            "split": "",
            "pair_id": "",
            "is_paired_real": False,
            "paired_real_path": "",
        },
        {
            "path": "fake/mcnet/00003_to_00004.png",
            "label": 1,
            "attack": "MCNet",
            "family": "warping",
            "source_id": "00003",
            "target_id": "00004",
            "subject_group": "",
            "split": "",
            "pair_id": "",
            "is_paired_real": False,
            "paired_real_path": "",
        },
        {
            "path": "real/DaGAN/00002.png",
            "label": 0,
            "attack": "DaGAN",
            "family": "warping",
            "source_id": "",
            "target_id": "00002",
            "subject_group": "",
            "split": "",
            "pair_id": "",
            "is_paired_real": False,
            "paired_real_path": "",
        },
        {
            "path": "real/MCNET/00004.png",
            "label": 0,
            "attack": "MCNet",
            "family": "warping",
            "source_id": "",
            "target_id": "00004",
            "subject_group": "",
            "split": "",
            "pair_id": "",
            "is_paired_real": False,
            "paired_real_path": "",
        },
    ]
    for i in range(100, 180, 2):
        s, t = f"{i:05d}", f"{i + 1:05d}"
        rows.append(
            {
                "path": f"fake/dagan/{s}_to_{t}.png",
                "label": 1,
                "attack": "DaGAN",
                "family": "warping",
                "source_id": s,
                "target_id": t,
                "subject_group": "",
                "split": "",
                "pair_id": "",
                "is_paired_real": False,
                "paired_real_path": "",
            }
        )
        rows.append(
            {
                "path": f"real/DaGAN/{t}.png",
                "label": 0,
                "attack": "DaGAN",
                "family": "warping",
                "source_id": "",
                "target_id": t,
                "subject_group": "",
                "split": "",
                "pair_id": "",
                "is_paired_real": False,
                "paired_real_path": "",
            }
        )

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    split_df = assign_subject_splits(df, seed=7)
    verify_zero_subject_leakage(split_df)

    chain = split_df.iloc[:5]
    assert chain["subject_group"].nunique() == 1
    assert chain["subject_group"].iloc[0] == "00001"
    assert chain["split"].nunique() == 1

    leaked_target = split_df.copy()
    val_idx = leaked_target[leaked_target["split"] == "val"].index[0]
    train_tgt = leaked_target[leaked_target["split"] == "train"]["target_id"].iloc[0]
    leaked_target.at[val_idx, "target_id"] = train_tgt
    with pytest.raises(ValueError, match="leakage"):
        verify_zero_subject_leakage(leaked_target)

    leaked_cross = split_df.copy()
    test_idx = leaked_cross[leaked_cross["split"] == "test"].index[0]
    train_src = leaked_cross[(leaked_cross["split"] == "train") & (leaked_cross["label"] == 1)][
        "source_id"
    ].iloc[0]
    leaked_cross.at[test_idx, "target_id"] = train_src
    with pytest.raises(ValueError, match="leakage"):
        verify_zero_subject_leakage(leaked_cross)


# ---------------------------------------------------------------------------
# 3) Disjoint Cross-Generator Fold Masks (one_to_five, nested_loao, cross_family)
# ---------------------------------------------------------------------------


def test_disjoint_cross_generator_protocol_folds_and_masks() -> None:
    catalog = _make_synthetic_catalog(n_per_attack=120)
    df, _ = build_subset_manifest(subset="fast_debug", catalog=catalog, seed=42)
    all_atk_set = {a[0] for a in ALL_ATTACKS}

    o2f_folds = get_protocol_folds("one_to_five")
    assert len(o2f_folds) == 6
    for fold in o2f_folds:
        assert len(fold.train_attacks) == 1
        assert len(fold.val_attacks) == 1
        assert len(fold.test_attacks) == 5
        assert set(fold.train_attacks).isdisjoint(fold.val_attacks)
        assert set(fold.train_attacks).isdisjoint(fold.test_attacks)
        assert set(fold.train_attacks) | set(fold.test_attacks) == all_atk_set

    o2f_strict = get_protocol_folds("one_to_five", exclude_val_from_one_to_five_test=True)
    for fold in o2f_strict:
        assert len(fold.test_attacks) == 4
        assert set(fold.val_attacks).isdisjoint(fold.test_attacks)

    loao_folds = get_protocol_folds("nested_loao")
    assert len(loao_folds) == 6
    for fold in loao_folds:
        tr, va, te = set(fold.train_attacks), set(fold.val_attacks), set(fold.test_attacks)
        assert (len(tr), len(va), len(te)) == (4, 1, 1)
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert (tr | va | te) == all_atk_set

    cf_folds = get_protocol_folds("cross_family")
    assert [f.fold_name for f in cf_folds] == ["warping_to_latent", "latent_to_warping"]
    assert cf_folds[0].test_attacks == ("HyperReenact",)
    assert cf_folds[1].train_attacks == ("HyperReenact",)
    for fold in cf_folds:
        tr, va, te = set(fold.train_attacks), set(fold.val_attacks), set(fold.test_attacks)
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert (tr | va | te) == all_atk_set

    for protocol_folds in (o2f_folds, loao_folds, cf_folds):
        for fold in protocol_folds:
            for policy in ("matched_attack", "all_split"):
                masks = get_fold_masks(df, fold, real_policy=policy)
                m_tr, m_va, m_te = masks["train"], masks["val"], masks["test"]
                assert m_tr.any() and m_va.any() and m_te.any()
                assert not np.any(m_tr & m_va)
                assert not np.any(m_tr & m_te)
                assert not np.any(m_va & m_te)

                parts = apply_protocol_fold(df, fold, real_policy=policy)
                tr_fake_atks = set(parts["train"].query("label == 1")["attack"])
                va_fake_atks = set(parts["val"].query("label == 1")["attack"])
                te_fake_atks = set(parts["test"].query("label == 1")["attack"])
                assert tr_fake_atks == set(fold.train_attacks)
                assert va_fake_atks == set(fold.val_attacks)
                assert te_fake_atks == set(fold.test_attacks)
                assert tr_fake_atks.isdisjoint(va_fake_atks)
                assert tr_fake_atks.isdisjoint(te_fake_atks)

                combined = pd.concat([parts["train"], parts["val"], parts["test"]], ignore_index=True)
                verify_zero_subject_leakage(combined)

                if policy == "matched_attack":
                    for sp_name, sp_df in parts.items():
                        assert (sp_df["label"] == 1).sum() == (sp_df["label"] == 0).sum(), (
                            f"Imbalanced fold {fold.fold_name}/{sp_name}"
                        )

    cell_mask = get_attack_eval_mask(df, "HyperReenact", split="test", real_policy="matched_attack")
    cell_df = df.loc[cell_mask]
    assert set(cell_df["split"]) == {"test"}
    assert set(cell_df["attack"]) == {"HyperReenact"}
    assert (cell_df["label"] == 1).sum() == 15
    assert (cell_df["label"] == 0).sum() == 15


# ---------------------------------------------------------------------------
# 4) Paired Train Mode, Paired Batch Sampling & Representativeness Check
# ---------------------------------------------------------------------------


def test_paired_train_mode_and_paired_batch_sampling(tmp_path: Path) -> None:
    fake_root, real_root, ffhq_root = _create_tiny_hqreenact_on_disk(tmp_path, n_per_attack=20)
    catalog = scan_hqreenact(fake_root=fake_root, real_root=real_root)
    subset_df, full_df = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=20,
        n_real_per_attack=20,
        seed=42,
    )

    report = check_subset_representativeness(
        subset_df, full_df, sample_size=60, image_size=64, seed=42, compute_image_stats=True
    )
    assert report["passed"] is True
    assert set(report["image_stats"]["overall"].keys()) == {
        "luminance",
        "contrast",
        "lap_var",
        "hf_ratio",
    }
    assert "Representativeness Check" in format_representativeness_report(report)

    val_test_before = subset_df[subset_df["split"].isin(["val", "test"])].reset_index(drop=True)
    paired_df = build_paired_train_manifest(subset_df, ffhq_root=ffhq_root, require_all=True)
    verify_zero_subject_leakage(paired_df)

    val_test_after = paired_df[paired_df["split"].isin(["val", "test"])].sort_values(
        by=["split", "attack", "label", "source_id", "target_id", "path"], kind="mergesort"
    ).reset_index(drop=True)
    val_test_before_sorted = val_test_before.sort_values(
        by=["split", "attack", "label", "source_id", "target_id", "path"], kind="mergesort"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(val_test_after, val_test_before_sorted)
    assert not val_test_after["is_paired_real"].any()
    assert (val_test_after["pair_id"] == "").all()

    train_df = paired_df[paired_df["split"] == "train"].reset_index(drop=True)
    assert (train_df["label"] == 1).sum() == (train_df["label"] == 0).sum()
    assert (train_df[train_df["label"] == 0]["is_paired_real"]).all()
    assert (train_df["pair_id"] != "").all()

    ds = HQReenactDataset(train_df, output_format="numpy", verify_files=True)
    sampler = PairedBatchSampler(train_df, batch_size=8, shuffle=True, drop_last=False, seed=42)
    assert len(sampler) == (len(train_df) // 2 + 3) // 4

    seen_indices: list[int] = []
    for batch_idx in sampler:
        assert len(batch_idx) % 2 == 0
        assert len(batch_idx) <= 8
        items = [ds[i] for i in batch_idx]
        labels = [it["label"] for it in items]
        assert sum(labels) == len(labels) // 2
        for j in range(0, len(items), 2):
            fake_item, real_item = items[j], items[j + 1]
            assert fake_item["label"] == 1 and real_item["label"] == 0
            assert fake_item["pair_id"] == real_item["pair_id"]
            assert fake_item["source_id"] == real_item["source_id"]
            assert fake_item["image"].shape == (3, 64, 64)
            assert real_item["image"].shape == (3, 64, 64)
        seen_indices.extend(batch_idx)

    assert sorted(seen_indices) == list(range(len(train_df)))

    ep0 = list(sampler)
    sampler.set_epoch(1)
    ep1 = list(sampler)
    assert ep0 != ep1

    with pytest.raises(ValueError, match="even batch_size"):
        PairedBatchSampler(train_df, batch_size=5)


# ---------------------------------------------------------------------------
# 5) Aligned 1.3x Face Crop & .tar Shard Pack/Unpack
# ---------------------------------------------------------------------------


def test_face_crop_and_tar_shard_pack_unpack(tmp_path: Path) -> None:
    box = expand_face_bbox((60, 60, 180, 180), width=256, height=256, margin=1.3)
    assert box[2] - box[0] == box[3] - box[1]
    assert box[2] - box[0] == round(120 * 1.3)
    assert 0 <= box[0] < box[2] <= 256 and 0 <= box[1] < box[3] <= 256

    sample_img = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, size=(256, 256, 3), dtype=np.uint8), mode="RGB"
    )
    cropped = crop_face_image(sample_img, target_size=224, margin=1.3, detector="ffhq_aligned")
    assert cropped.size == (224, 224)
    assert cropped.mode == "RGB"

    fake_root, real_root, _ = _create_tiny_hqreenact_on_disk(tmp_path, n_per_attack=4, size=64)
    catalog = scan_hqreenact(fake_root=fake_root, real_root=real_root)
    subset_df, _ = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=4,
        n_real_per_attack=4,
        seed=42,
    )

    pack_dir = tmp_path / "shards_out"
    res = pack_subset_to_tar_shards(
        manifest_df=subset_df,
        output_dir=pack_dir,
        subset_name="tiny_crop",
        face_crop=True,
        crop_margin=1.3,
        image_size=224,
        images_per_shard=20,
    )
    assert res["num_images"] == len(subset_df) == 48
    assert len(res["shard_paths"]) == 3
    assert res["manifest_path"].is_file()
    assert res["metadata_path"].is_file()

    unpack_dir = tmp_path / "content_datasets"
    unpacked_manifest = unpack_tar_shards(res["shard_paths"], unpack_dir)
    assert unpacked_manifest.is_file()

    ds = HQReenactDataset(unpacked_manifest, root_dir=unpack_dir, output_format="pil", verify_files=True)
    assert len(ds) == 48
    assert ds[0]["image"].size == (224, 224)
    assert ds[0]["image"].mode == "RGB"


# ---------------------------------------------------------------------------
# 6) GenD Training Augmentations & Sec. 4.6 Evaluation Degradation Suite
# ---------------------------------------------------------------------------


def test_gend_train_augmentations_and_eval_degradations() -> None:
    rng = np.random.default_rng(99)
    base = rng.integers(30, 225, size=(256, 256, 3), dtype=np.uint8)
    base[::2, ::2] = 240
    img = Image.fromarray(base, mode="RGB")

    for tfm in (
        RandomHorizontalFlip(p=1.0),
        RandomAffine(p=1.0),
        RandomGaussianBlur(sigma_range=(1.0, 1.5), p=1.0),
        RandomColorJitter(p=1.0),
        RandomJPEGCompression(quality_range=(50, 70), p=1.0),
    ):
        out = tfm(img)
        assert isinstance(out, Image.Image)
        assert out.mode == "RGB"
        assert out.size == (256, 256)

    pipe_a = build_train_augmentations(image_size=224, seed=42)
    pipe_b = build_train_augmentations(image_size=224, seed=42)
    out_a = pipe_a(img)
    out_b = pipe_b(img)
    assert out_a.size == (224, 224)
    assert np.array_equal(np.asarray(out_a), np.asarray(out_b))

    arr = ToNormalizedArray()(out_a)
    assert arr.shape == (3, 224, 224)
    assert arr.dtype == np.float32

    suite = build_eval_degradation_suite(image_size=224)
    for required_key in (
        "clean",
        "blur_sigma_0.5",
        "blur_sigma_1",
        "blur_sigma_2",
        "blur_sigma_3",
        "jpeg_q100",
        "jpeg_q80",
        "jpeg_q60",
        "jpeg_q40",
        "jpeg_q20",
        "resize_224",
        "resize_112",
        "resize_64",
    ):
        assert required_key in suite

    clean_out = suite["clean"](img)
    assert clean_out.size == (224, 224)
    assert _lap_var(suite["blur_sigma_3"](img)) < _lap_var(suite["blur_sigma_1"](img)) < _lap_var(clean_out)

    clean_arr = np.asarray(clean_out, dtype=np.float32)
    mse_q80 = float(np.mean((np.asarray(suite["jpeg_q80"](img), dtype=np.float32) - clean_arr) ** 2))
    mse_q20 = float(np.mean((np.asarray(suite["jpeg_q20"](img), dtype=np.float32) - clean_arr) ** 2))
    assert mse_q20 > mse_q80 > 0.0

    res_224 = suite["resize_224"](img)
    res_112 = suite["resize_112"](img)
    res_64 = suite["resize_64"](img)
    assert res_224.size == res_112.size == res_64.size == (224, 224)
    assert _lap_var(res_64) < _lap_var(res_112) < _lap_var(res_224)

    assert isinstance(get_eval_degradation("blur_sigma_1.5"), GaussianBlurDegradation)
    assert isinstance(get_eval_degradation("jpeg_q40"), JPEGDegradation)
    assert isinstance(get_eval_degradation("resize_112"), ResizeDegradation)
    with pytest.raises(ValueError, match="Unknown evaluation degradation"):
        get_eval_degradation("invalid_deg")


# ---------------------------------------------------------------------------
# 7) Master Step 1 Ordered Runner Verification (Command Order + Dry Run)
# ---------------------------------------------------------------------------


def test_step01_runner_command_order_and_dry_run(tmp_path: Path, capsys) -> None:
    args = parse_runner_args(
        [
            "--subset",
            "dev",
            "--face-crop",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--shards-dir",
            str(tmp_path / "shards"),
            "--dry-run",
        ]
    )
    steps, outputs = build_step01_commands(args)
    assert len(steps) == 4
    modules_in_order = [cmd[2] for _, cmd in steps]
    assert modules_in_order == [
        "deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols",
        "deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite",
        "deepfake_gen.step01_data_preparation.s03_face_crop_and_pack_colab_tar_shards",
        "deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler",
    ]
    assert "step01_hqreenact_dev_facecrop_1p3x_224" in outputs["shard_out_dir"].name

    # Dry-run executes cleanly and prints Colab Pro handoff warnings
    run_step01_main(
        [
            "--subset",
            "dev",
            "--face-crop",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--shards-dir",
            str(tmp_path / "shards"),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr().out
    assert "[DRY RUN]" in captured
    assert "COLAB PRO HANDOFF WARNING" in captured


def test_s04_verify_all_and_colab_notebook_golden_rules(tmp_path: Path) -> None:
    import ast
    import json

    # 1) Verify s04 --verify-all end-to-end on unpacked shards (matches Colab Cell 4)
    fake_root, real_root, _ = _create_tiny_hqreenact_on_disk(tmp_path, n_per_attack=10, size=64)
    catalog = scan_hqreenact(fake_root=fake_root, real_root=real_root)
    subset_df, _ = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=10,
        n_real_per_attack=10,
        seed=42,
    )
    packed = pack_subset_to_tar_shards(
        manifest_df=subset_df,
        output_dir=tmp_path / "shards",
        subset_name="tiny_colab",
        face_crop=True,
        image_size=224,
    )
    unpack_dir = tmp_path / "unpacked"
    unpacked_manifest = unpack_tar_shards(packed["shard_paths"], unpack_dir)
    out_json = tmp_path / "reports" / "colab_verify.json"

    s04_main(
        [
            "--manifest",
            str(unpacked_manifest),
            "--root-dir",
            str(unpack_dir),
            "--batch-size",
            "16",
            "--verify-all",
<<<<<<< HEAD
<<<<<<< HEAD
            "--max-verify-files",
            "16",
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
            "--output-json",
            str(out_json),
        ]
    )
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert report["num_images"] == 120
<<<<<<< HEAD
<<<<<<< HEAD
    assert report["files_existence_checked"] == 16
    assert report["protocols_verified"] == {"one_to_five": 6, "nested_loao": 6, "cross_family": 2}
    assert report["eval_degradations_verified"] == 14

    # 2) Verify BOTH Colab notebooks obey Golden Rule #1 (<= 5 cells) and have valid Python syntax
    for nb_name in (
        "01_step01_data_preparation_and_verify.ipynb",
        "01_step01_simple_no_tar.ipynb",
    ):
        nb_path = resolve_repo_root() / "colab" / nb_name
        assert nb_path.is_file()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert len(nb["cells"]) <= 5
        full_source = "\n".join("".join(c["source"]) for c in nb["cells"])
        assert "LouisDple/GAN-deepfake-classification" in full_source
        assert (
            "deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler"
            in full_source
        )
        if nb_name == "01_step01_simple_no_tar.ipynb":
            non_comment_code = "\n".join(
                line
                for c in nb["cells"]
                for line in c["source"]
                if not line.lstrip().startswith("#")
            )
            assert "tarfile" not in non_comment_code
            assert '"tar"' not in non_comment_code
            assert "--max-verify-files" in non_comment_code
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                py_lines = [
                    line
                    for line in cell["source"]
                    if not line.lstrip().startswith("!") and not line.lstrip().startswith("--")
                ]
                ast.parse("".join(py_lines))
=======
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
    assert report["protocols_verified"] == {"one_to_five": 6, "nested_loao": 6, "cross_family": 2}
    assert report["eval_degradations_verified"] == 14

    # 2) Verify Colab notebook obeys Golden Rule #1 (<= 5 cells) and has valid Python syntax
    nb_path = resolve_repo_root() / "colab" / "01_step01_data_preparation_and_verify.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) <= 5
    full_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "LouisDple/GAN-deepfake-classification" in full_source
    assert "deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler" in full_source
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            # Strip Colab shell bangs ("!...") before AST syntax validation
            py_lines = [
                line
                for line in cell["source"]
                if not line.lstrip().startswith("!") and not line.lstrip().startswith("--")
            ]
            ast.parse("".join(py_lines))
<<<<<<< HEAD
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22


# ---------------------------------------------------------------------------
# 8) Real HQReenact Dataset Verification (runs automatically when data/ exists)
# ---------------------------------------------------------------------------


def test_real_hqreenact_presets_and_zero_leakage_if_available() -> None:
    cfg = load_yaml_config("configs/datasets.yaml")
    fake_root = Path(cfg["hqreenact"]["fake_root"])
    real_root = Path(cfg["hqreenact"]["real_root"])
    if not (fake_root.is_dir() and real_root.is_dir()):
        pytest.skip("Local HQReenact data/ directory not present.")

    catalog = scan_hqreenact(config=cfg)
    assert len(catalog) == 69988

    fast_df, _ = build_subset_manifest(subset="fast_debug", catalog=catalog, seed=42, config=cfg)
    assert len(fast_df) == 1200
    verify_zero_subject_leakage(fast_df)

    dev_df, _ = build_subset_manifest(subset="dev", catalog=catalog, seed=42, config=cfg)
    assert len(dev_df) == 12000
    verify_zero_subject_leakage(dev_df)

    full_df, _ = build_subset_manifest(subset="full", catalog=catalog, seed=42, config=cfg)
    assert len(full_df) == 69988
    verify_zero_subject_leakage(full_df)
