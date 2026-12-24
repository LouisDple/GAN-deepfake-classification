"""Step 1.4 — PyTorch-Compatible HQReenact Dataset & GenD Paired Batch Sampler.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 1)
================================================================================
- ``HQReenactDataset`` loads images listed in any Step 1 manifest CSV / DataFrame,
  resolving relative paths seamlessly against ``root_dir`` (e.g. ``/content/datasets``
  after unpacking ``.tar`` shards on Colab Pro, or local ``data/``).
- ``PairedBatchSampler`` implements GenD Sec. 4.4 paired mini-batch sampling:
  every mini-batch has exact even length ``batch_size``, exact 50/50 fake/real
  balance, and places each training fake ``XXXXX_to_YYYYY.png`` right next to its
  matched FFHQ real counterpart ``XXXXX.png`` (sharing ``pair_id == source_id``).

Local CPU vs. Google Colab Pro Compatibility
--------------------------------------------
When PyTorch is installed (Colab Pro), ``HQReenactDataset`` subclasses
``torch.utils.data.Dataset`` and ``PairedBatchSampler`` subclasses
``torch.utils.data.Sampler`` so ``build_dataloader(...)`` returns a native
``torch.utils.data.DataLoader``. On local CPU environments without PyTorch, both
classes work cleanly with NumPy/PIL outputs for fast unit testing & verification.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SANITY VERIFICATION)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Verify loading sample batches from a manifest CSV on local CPU:
     python3 src/deepfake_gen/step01_data_preparation/s04_pytorch_dataset_and_paired_batch_sampler.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv --num-samples 16

2. Verify loading from an unpacked Colab shard directory:
     python3 src/deepfake_gen/step01_data_preparation/s04_pytorch_dataset_and_paired_batch_sampler.py --manifest /content/datasets/manifest.csv --root-dir /content/datasets --num-samples 16

3. Verify paired batch sampling on a paired train manifest:
     python3 src/deepfake_gen/step01_data_preparation/s04_pytorch_dataset_and_paired_batch_sampler.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_paired_zero_leakage_manifest.csv --paired --batch-size 8

================================================================================
CLI OPTIONS
================================================================================
  --manifest PATH      Path to manifest CSV (required for CLI check)
  --root-dir PATH      Optional root folder resolving relative manifest paths
  --split NAME         Filter split to check: train | val | test | all (default: train)
  --image-size INT     Resize target for GenD train transform check (default: 224)
  --num-samples INT    Number of samples to load and validate (default: 16)
  --paired             Validate PairedBatchSampler on train split
  --batch-size INT     Batch size for paired check or PyTorch DataLoader check (default: 8)
<<<<<<< HEAD
<<<<<<< HEAD
  --verify-all            Full end-to-end check (zero leakage, all 3 protocols, files check,
                          augmentations + Sec. 4.6 degradations, and PyTorch DataLoader)
  --max-verify-files INT  When --verify-all is set, check at most N files for existence
                          (0 = check all files; use e.g. 64 on Google Drive FUSE for speed)
  --output-json PATH      Optional JSON path to save the verification summary (e.g. on Google Drive)
=======
  --verify-all         Full end-to-end check (zero leakage, all 3 protocols, all files present,
                       augmentations + Sec. 4.6 degradations, and PyTorch DataLoader when installed)
  --output-json PATH   Optional JSON path to save the verification summary (e.g. on Google Drive)
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
  --verify-all         Full end-to-end check (zero leakage, all 3 protocols, all files present,
                       augmentations + Sec. 4.6 degradations, and PyTorch DataLoader when installed)
  --output-json PATH   Optional JSON path to save the verification summary (e.g. on Google Drive)
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import numpy as np
import pandas as pd
from PIL import Image

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    get_fold_masks,
    get_protocol_folds,
    load_manifest,
    verify_zero_subject_leakage,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    CLIP_MEAN,
    CLIP_STD,
    ToNormalizedArray,
    build_eval_degradation_suite,
    build_train_augmentations,
)
from deepfake_gen.utils.io import detect_runtime_env, resolve_repo_root

try:
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader as _TorchDataLoader
    from torch.utils.data import Dataset as _DatasetBase
    from torch.utils.data import Sampler as _SamplerBase

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    _TorchDataLoader = None

    class _DatasetBase:  # type: ignore[no-redef]
        pass

    class _SamplerBase:  # type: ignore[no-redef]
        pass


# ==============================================================================
# 1. HQReenactDataset
# ==============================================================================


class HQReenactDataset(_DatasetBase):
    """Dataset reading HQReenact images from a manifest CSV or DataFrame.

    Stores metadata in flat Python lists on init to avoid per-item pandas overhead
    inside multi-worker PyTorch DataLoaders.
    """

    def __init__(
        self,
        manifest: pd.DataFrame | str | Path,
        root_dir: str | Path | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        return_metadata: bool = True,
        output_format: Literal["auto", "pil", "numpy", "torch"] = "auto",
        norm_mean: tuple[float, float, float] = CLIP_MEAN,
        norm_std: tuple[float, float, float] = CLIP_STD,
        verify_files: bool = False,
    ) -> None:
        self.manifest = (
            manifest.reset_index(drop=True).copy()
            if isinstance(manifest, pd.DataFrame)
            else load_manifest(manifest)
        )
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.transform = transform
        self.return_metadata = bool(return_metadata)
        self.output_format = output_format
        self._to_array = ToNormalizedArray(mean=norm_mean, std=norm_std)

        repo_root = resolve_repo_root()
        resolved_paths: list[Path] = []
        for p_str in self.manifest["path"].astype(str).tolist():
            p = Path(p_str)
            if p.is_absolute():
                resolved = p
<<<<<<< HEAD
<<<<<<< HEAD
            elif self.root_dir is not None:
                # Resolve directly without per-file .exists() syscalls (avoids slow Drive FUSE init).
                resolved = self.root_dir / p
            else:
                resolved = p if p.exists() else (repo_root / p)
=======
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
            elif self.root_dir is not None and (self.root_dir / p).exists():
                resolved = self.root_dir / p
            elif p.exists():
                resolved = p
            elif self.root_dir is not None:
                resolved = self.root_dir / p
            else:
                resolved = repo_root / p
<<<<<<< HEAD
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
            resolved_paths.append(resolved)

        if verify_files:
            missing = [str(p) for p in resolved_paths if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} image(s) missing from manifest (e.g. {missing[0]})."
                )

        self._paths: list[Path] = resolved_paths
        self._labels: list[int] = self.manifest["label"].astype(int).tolist()
        self._attacks: list[str] = self.manifest["attack"].astype(str).tolist()
        self._families: list[str] = (
            self.manifest["family"].astype(str).tolist()
            if "family" in self.manifest.columns
            else [""] * len(self.manifest)
        )
        self._splits: list[str] = (
            self.manifest["split"].astype(str).tolist()
            if "split" in self.manifest.columns
            else [""] * len(self.manifest)
        )
        self._source_ids: list[str] = (
            self.manifest["source_id"].astype(str).tolist()
            if "source_id" in self.manifest.columns
            else [""] * len(self.manifest)
        )
        self._target_ids: list[str] = (
            self.manifest["target_id"].astype(str).tolist()
            if "target_id" in self.manifest.columns
            else [""] * len(self.manifest)
        )
        self._subject_groups: list[str] = (
            self.manifest["subject_group"].astype(str).tolist()
            if "subject_group" in self.manifest.columns
            else [""] * len(self.manifest)
        )
        self._pair_ids: list[str] = (
            self.manifest["pair_id"].astype(str).tolist()
            if "pair_id" in self.manifest.columns
            else [""] * len(self.manifest)
        )

    def __len__(self) -> int:
        return len(self._paths)

    def _convert_output(self, image_obj: Any) -> Any:
        if not isinstance(image_obj, Image.Image):
            return image_obj
        if self.output_format in ("auto", "pil"):
            return image_obj
        if self.output_format == "numpy":
            return self._to_array(image_obj)
        if self.output_format == "torch":
            if not HAS_TORCH:
                raise ImportError("output_format='torch' requires PyTorch to be installed.")
            return torch.from_numpy(self._to_array(image_obj).copy())
        raise ValueError(f"Unsupported output_format: {self.output_format}")

    def __getitem__(self, idx: int) -> dict[str, Any] | tuple[Any, int]:
        path = self._paths[idx]
        with Image.open(path) as im:
            img: Any = im.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            else:
                img = img.copy()

        img = self._convert_output(img)
        label = self._labels[idx]

        if not self.return_metadata:
            return img, label

        return {
            "image": img,
            "label": label,
            "attack": self._attacks[idx],
            "family": self._families[idx],
            "split": self._splits[idx],
            "source_id": self._source_ids[idx],
            "target_id": self._target_ids[idx],
            "subject_group": self._subject_groups[idx],
            "pair_id": self._pair_ids[idx],
            "path": path.as_posix(),
            "index": idx,
        }


# ==============================================================================
# 2. PairedBatchSampler (GenD Sec. 4.4 Paired Mini-Batches)
# ==============================================================================


class PairedBatchSampler(_SamplerBase):
    """Yield flat mini-batches ``[fake_0, real_0, fake_1, real_1, ...]`` of matched pairs.

    Every yielded batch guarantees:
      - Exact 50/50 fake/real class balance.
      - Every training fake ``XXXXX_to_YYYYY.png`` is paired with its exact FFHQ real
        counterpart ``XXXXX.png`` inside the same mini-batch.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        batch_size: int = 128,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size < 2 or batch_size % 2 != 0:
            raise ValueError(
                f"PairedBatchSampler requires an even batch_size >= 2, got {batch_size}."
            )
        if "pair_id" not in manifest.columns:
            raise ValueError("PairedBatchSampler requires a 'pair_id' column in the manifest.")

        self.batch_size = int(batch_size)
        self.pairs_per_batch = self.batch_size // 2
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        by_pair: dict[str, dict[int, list[int]]] = defaultdict(lambda: {0: [], 1: []})
        df = manifest.reset_index(drop=True)
        for idx, (pid, lbl) in enumerate(
            zip(df["pair_id"].astype(str).tolist(), df["label"].astype(int).tolist())
        ):
            if not pid:
                continue
            by_pair[pid][lbl].append(idx)

        pairs: list[tuple[int, int]] = []
        malformed: list[str] = []
        for pid in sorted(by_pair):
            reals = by_pair[pid][0]
            fakes = by_pair[pid][1]
            if len(fakes) == 1 and len(reals) == 1:
                pairs.append((fakes[0], reals[0]))
            else:
                malformed.append(f"{pid}(fakes={len(fakes)},reals={len(reals)})")

        if malformed:
            raise ValueError(
                f"Malformed pair_id entries (expected 1 fake + 1 real each): {malformed[:5]}"
            )
        if not pairs:
            raise ValueError("No valid (fake, real) pairs found in manifest.")

        self.pairs: list[tuple[int, int]] = pairs

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed for deterministic cross-epoch shuffling."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n_pairs = len(self.pairs)
        if self.drop_last:
            return n_pairs // self.pairs_per_batch
        return (n_pairs + self.pairs_per_batch - 1) // self.pairs_per_batch

    def __iter__(self) -> Iterator[list[int]]:
        n_pairs = len(self.pairs)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            order = rng.permutation(n_pairs)
        else:
            order = np.arange(n_pairs)

        for start in range(0, n_pairs, self.pairs_per_batch):
            chunk = order[start : start + self.pairs_per_batch]
            if self.drop_last and len(chunk) < self.pairs_per_batch:
                break
            batch_indices: list[int] = []
            for p_idx in chunk:
                fake_idx, real_idx = self.pairs[int(p_idx)]
                batch_indices.append(fake_idx)
                batch_indices.append(real_idx)
            yield batch_indices


def build_dataloader(
    dataset: HQReenactDataset,
    batch_size: int = 128,
    shuffle: bool = True,
    paired: bool = False,
    drop_last: bool = False,
    num_workers: int = 2,
    pin_memory: bool = False,
    seed: int = 42,
):
    """Build a PyTorch ``DataLoader`` for either standard or paired GenD training."""
    if not HAS_TORCH or _TorchDataLoader is None:
        raise ImportError("build_dataloader requires PyTorch to be installed.")

    if paired:
        sampler = PairedBatchSampler(
            dataset.manifest,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            seed=seed,
        )
        return _TorchDataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return _TorchDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


# ==============================================================================
# 3. Standalone CLI Sanity Check
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 1.4: Sanity-check HQReenactDataset (and optional PairedBatchSampler) loading."
    )
    parser.add_argument("--manifest", required=True, help="Path to a Step 1 manifest CSV.")
    parser.add_argument("--root-dir", default=None, help="Optional root folder for relative image paths.")
    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="train",
        help="Split to validate (default: train).",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Augmented image size (default: 224).")
    parser.add_argument("--num-samples", type=int, default=16, help="Samples to load (default: 16).")
    parser.add_argument("--paired", action="store_true", help="Verify PairedBatchSampler on train pairs.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for paired check or PyTorch DataLoader check (default: 8).",
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
<<<<<<< HEAD
<<<<<<< HEAD
        help="Run full end-to-end verification (zero leakage, all 3 protocols, files check, degradations, PyTorch DataLoader).",
    )
    parser.add_argument(
        "--max-verify-files",
        type=int,
        default=0,
        help="When --verify-all is set, verify existence of at most N files (0 = all files; e.g. 64 for fast Drive FUSE checks).",
=======
        help="Run full end-to-end verification (zero leakage, all 3 protocols, all files, degradations, PyTorch DataLoader).",
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
        help="Run full end-to-end verification (zero leakage, all 3 protocols, all files, degradations, PyTorch DataLoader).",
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional JSON path to save verification summary (useful for saving results to Google Drive).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    full_df = load_manifest(args.manifest)

    if args.verify_all:
        env = detect_runtime_env()
        leak_summary = verify_zero_subject_leakage(full_df)

        protocol_counts: dict[str, int] = {}
        for proto in ("one_to_five", "nested_loao", "cross_family"):
            folds = get_protocol_folds(proto)
            for fold in folds:
                masks = get_fold_masks(full_df, fold, real_policy="matched_attack")
                assert masks["train"].any() and masks["val"].any() and masks["test"].any()
            protocol_counts[proto] = len(folds)

        tfm = build_train_augmentations(image_size=args.image_size, seed=42)
        output_fmt: Literal["torch", "numpy"] = "torch" if HAS_TORCH else "numpy"
<<<<<<< HEAD
<<<<<<< HEAD
        check_all = args.max_verify_files <= 0
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
        ds_all = HQReenactDataset(
            manifest=full_df,
            root_dir=args.root_dir,
            transform=tfm,
            output_format=output_fmt,
<<<<<<< HEAD
<<<<<<< HEAD
            verify_files=check_all,
        )

        # When --max-verify-files N > 0 (e.g. on Google Drive FUSE), verify a stratified sample of N files.
        files_checked = len(ds_all)
        if not check_all:
            n_check_files = min(int(args.max_verify_files), len(ds_all))
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(len(ds_all), size=n_check_files, replace=False)
            missing = [str(ds_all._paths[int(i)]) for i in sample_idx if not ds_all._paths[int(i)].is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)}/{n_check_files} sampled image(s) missing (e.g. {missing[0]})."
                )
            files_checked = n_check_files

        # Verify GenD Sec. 4.6 evaluation degradation suite on the first image.
=======
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
            verify_files=True,
        )

        # Verify GenD Sec. 4.6 evaluation degradation suite on the first unpacked image.
<<<<<<< HEAD
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
        suite = build_eval_degradation_suite(image_size=args.image_size)
        with Image.open(ds_all._paths[0]) as first_im:
            rgb_im = first_im.convert("RGB")
            for deg_fn in suite.values():
                deg_out = deg_fn(rgb_im)
                assert deg_out.size == (args.image_size, args.image_size)

        batch_shape: list[int]
        gpu_batch_dtype: str | None = None
        if HAS_TORCH:
            bs = min(args.batch_size, len(ds_all))
            loader = build_dataloader(
                ds_all,
                batch_size=bs,
                shuffle=True,
                paired=False,
                num_workers=0,
                seed=42,
            )
            batch = next(iter(loader))
            imgs = batch["image"]
            batch_shape = list(imgs.shape)
            if torch.cuda.is_available():
                target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                _ = imgs.to(device="cuda", dtype=target_dtype)
                gpu_batch_dtype = str(target_dtype).replace("torch.", "")
        else:
            n_check = min(args.num_samples, len(ds_all))
            first_item = ds_all[0]
            batch_shape = [n_check, *list(first_item["image"].shape)]

        summary = {
            "status": "PASS",
            "manifest": str(args.manifest),
            "root_dir": str(args.root_dir) if args.root_dir else None,
            "num_images": int(len(full_df)),
<<<<<<< HEAD
<<<<<<< HEAD
            "files_existence_checked": int(files_checked),
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
            "split_counts": {
                sp: int((full_df["split"] == sp).sum()) for sp in ("train", "val", "test")
            },
            "unique_subject_ids_per_split": leak_summary,
            "protocols_verified": protocol_counts,
            "eval_degradations_verified": len(suite),
            "torch_installed": HAS_TORCH,
            "batch_shape": batch_shape,
            "gpu_batch_dtype": gpu_batch_dtype,
            "runtime": env,
        }

        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[Step 1.4 OK] Saved verification JSON -> {out_path}")

        print(
            f"[Step 1.4 OK] Full end-to-end verification PASSED on {len(full_df)} images | "
            f"zero leakage={leak_summary} | protocols={protocol_counts} | "
            f"degradations={len(suite)} | batch_shape={batch_shape} | "
            f"gpu={env['gpu_name'] or 'CPU'} ({gpu_batch_dtype or 'float32'})"
        )
        return

    df = (
        full_df[full_df["split"] == args.split].reset_index(drop=True)
        if args.split != "all"
        else full_df
    )

    tfm = build_train_augmentations(image_size=args.image_size, seed=42)
    ds = HQReenactDataset(
        manifest=df,
        root_dir=args.root_dir,
        transform=tfm,
        output_format="numpy",
        verify_files=False,
    )

    if args.paired:
        sampler = PairedBatchSampler(df, batch_size=args.batch_size, shuffle=True, seed=42)
        first_batch = next(iter(sampler))
        items = [ds[i] for i in first_batch]
        for j in range(0, len(items), 2):
            assert items[j]["label"] == 1 and items[j + 1]["label"] == 0
            assert items[j]["pair_id"] == items[j + 1]["pair_id"]
        print(
            f"[Step 1.4 OK] PairedBatchSampler verified: {len(sampler)} batches of size {args.batch_size}, "
            f"sample shape={items[0]['image'].shape}, torch_installed={HAS_TORCH}"
        )
    else:
        n_check = min(args.num_samples, len(ds))
        shapes = set()
        labels = []
        for idx in range(n_check):
            item = ds[idx]
            shapes.add(item["image"].shape)
            labels.append(item["label"])
        assert shapes == {(3, args.image_size, args.image_size)}
        print(
            f"[Step 1.4 OK] HQReenactDataset verified on {n_check}/{len(ds)} '{args.split}' samples | "
            f"tensor_shape={(3, args.image_size, args.image_size)} | "
            f"labels(real={labels.count(0)}, fake={labels.count(1)}) | torch_installed={HAS_TORCH}"
        )


if __name__ == "__main__":
    main()
