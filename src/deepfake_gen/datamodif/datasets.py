"""Dataset and paired-batch sampler for HQReenact (works locally without PyTorch & natively on Colab Pro).

When PyTorch is installed (e.g. Google Colab Pro), ``HQReenactDataset`` subclasses
``torch.utils.data.Dataset`` and ``PairedBatchSampler`` subclasses ``torch.utils.data.Sampler``
so they plug directly into ``torch.utils.data.DataLoader``. On local CPU-only setups without
PyTorch installed, both classes remain fully functional and unit-testable.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import numpy as np
import pandas as pd
from PIL import Image

from deepfake_gen.data.augmentations import CLIP_MEAN, CLIP_STD, ToNormalizedArray
from deepfake_gen.data.manifest import load_manifest
from deepfake_gen.utils.io import resolve_repo_root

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


class HQReenactDataset(_DatasetBase):
    """Dataset reading HQReenact images from a manifest CSV or DataFrame.

    Supports both raw repository paths (``data/...``) and unpacked Colab SSD shard directories
    (``root_dir='/content/datasets'``).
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
            elif self.root_dir is not None and (self.root_dir / p).exists():
                resolved = self.root_dir / p
            elif p.exists():
                resolved = p
            elif self.root_dir is not None:
                resolved = self.root_dir / p
            else:
                resolved = repo_root / p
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


class PairedBatchSampler(_SamplerBase):
    """Batch sampler yielding exact ``(fake, paired_real)`` pairs per mini-batch (GenD Sec. 4.4).

    Every yielded batch has even length ``batch_size`` (or smaller final batch when
    ``drop_last=False``), exact 50/50 fake/real balance, and guarantees that every fake
    ``XXXXX_to_YYYYY.png`` appears alongside its matched FFHQ real counterpart ``XXXXX.png``
    inside the same mini-batch.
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
        """Set epoch index for deterministic shuffling across epochs."""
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
