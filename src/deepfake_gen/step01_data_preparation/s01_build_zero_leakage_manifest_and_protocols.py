"""Step 1.1 — Zero-Leakage HQReenact Manifest, Stratified Subsets, Protocols & FFHQ Pairing.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 1)
================================================================================
HQReenact fake images are named ``XXXXX_to_YYYYY.png`` where:
  - ``XXXXX`` (``source_id``) is the target identity & background being reenacted
    (0 / 34,991 exist in ``data/real_256/``).
  - ``YYYYY`` (``target_id``) is the driving face supplying pose & expression
    (34,991 / 34,991 exist in ``data/real_256/``).

Splitting naively by filename leaks driving faces across ``train / val / test``.
This script builds a deterministic Union-Find connected-component graph linking
every ``source_id`` and ``target_id`` BEFORE assigning 70/15/15 splits, guaranteeing
ZERO FFHQ identity leakage across splits.

What this module provides:
  1. ``scan_hqreenact``: Fast ``os.scandir`` catalog of all 6 generators (2 families).
  2. ``assign_subject_splits`` & ``verify_zero_subject_leakage``: Connected-component
     splits with strict source/target/cross-role leakage assertions.
  3. ``build_subset_manifest``: Deterministic stratified subsets:
     - ``fast_debug``: 100 fakes + 100 reals / attack =  1,200 images (instant checks)
     - ``dev`` *(default)*: 1,000 fakes + 1,000 reals / attack = 12,000 images (main runs)
     - ``full``: all ~69,988 HQReenact images (optional final verification)
  4. ``check_subset_representativeness``: Compares the sampled subset against the
     full ~70k pool (class balance, per-attack fractions, luminance, contrast,
     ``lap_var``, and ``hf_ratio`` with SMD + two-sample KS test).
  5. Cross-generator protocol helpers (``one_to_five``, ``nested_loao``, ``cross_family``)
     producing mutually disjoint boolean masks.
  6. Optional GenD Sec. 4.4 paired training mode (``build_paired_train_manifest``):
     matches ``XXXXX.png`` from ``DFG_FFHQ_ROOT`` for **train fakes only**, leaving
     ``val`` and ``test`` untouched and strictly subject-disjoint.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU (Recommended):** Scanning 69,988 filenames + building the ``dev``
  manifest + running ``--check-stats`` takes ~5–10 seconds locally on CPU.
- **GOOGLE COLAB PRO:** Do NOT scan 70k individual PNGs over Google Drive FUSE.
  Instead, generate the manifest + ``.tar`` shard locally (Steps 1.1–1.3), upload
  the shard to Google Drive, and unpack it onto Colab's local ``/content/`` SSD.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then run any command below:

1. Build the default ``dev`` (12,000-image) manifest + representativeness check:
     python3 src/deepfake_gen/step01_data_preparation/s01_build_zero_leakage_manifest_and_protocols.py --subset dev --check-stats --verify-protocols

2. Rapid 1,200-image smoke-test manifest:
     python3 src/deepfake_gen/step01_data_preparation/s01_build_zero_leakage_manifest_and_protocols.py --subset fast_debug --check-stats

3. Optional Phase 4 paired-training manifest (requires public FFHQ 256x256):
     DFG_FFHQ_ROOT=data/ffhq_256 python3 src/deepfake_gen/step01_data_preparation/s01_build_zero_leakage_manifest_and_protocols.py --subset dev --paired

(Or simply run the full Step 1 pipeline with: ``python3 run_step01.py --subset dev``)

================================================================================
CLI OPTIONS
================================================================================
  --config PATH             Datasets YAML config (default: configs/datasets.yaml)
  --subset NAME             Preset: fast_debug | dev (default) | full
  --output PATH             Output CSV path
                            (default: runs/step01_data_preparation/manifests/hqreenact_<subset>_zero_leakage_manifest.csv)
  --seed INT                Random seed override (default from YAML: 42)
  --paired                  Enable paired train mode using DFG_FFHQ_ROOT / YAML ffhq_256_root
  --paired-ffhq-root PATH   Explicit FFHQ 256x256 folder for paired train mode
  --check-stats             Run statistical representativeness check vs. full ~70k pool
  --stats-sample-size INT   Stratified sample size per pool for image stats (default: 240)
  --stats-json PATH         Path to save JSON representativeness report
                            (default when --check-stats is set:
                             runs/step01_data_preparation/reports/hqreenact_<subset>_representativeness_report.json)
  --verify-protocols        Print and verify disjointness for all 3 cross-generator protocols
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import ks_2samp

from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root

# Regex patterns matching HQReenact fake ("XXXXX_to_YYYYY.png") and real ("YYYYY.png") filenames.
FAKE_NAME_RE = re.compile(r"^(\d+)_to_(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)
REAL_NAME_RE = re.compile(r"^(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# Canonical column order shared by all Step 1 manifests and downstream datasets.
MANIFEST_COLUMNS = [
    "path",
    "label",
    "attack",
    "family",
    "source_id",
    "target_id",
    "subject_group",
    "split",
    "pair_id",
    "is_paired_real",
    "paired_real_path",
]

# Columns forced to str when reading CSVs so zero-padded IDs ("00000") are never cast to int/NaN.
_STRING_COLUMNS = {
    "path",
    "attack",
    "family",
    "source_id",
    "target_id",
    "subject_group",
    "split",
    "pair_id",
    "paired_real_path",
    "shard",
}


@dataclass(frozen=True)
class ProtocolFold:
    """Immutable definition of one cross-generator train / val / test fold."""

    protocol: str
    fold_name: str
    train_attacks: tuple[str, ...]
    val_attacks: tuple[str, ...]
    test_attacks: tuple[str, ...]


# ==============================================================================
# 1. Union-Find Connected Components (Zero-Leakage Subject Grouping)
# ==============================================================================


class _UnionFind:
    """Deterministic path-compressing Union-Find over string FFHQ subject IDs."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        if item and item not in self._parent:
            self._parent[item] = item

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            nxt = self._parent[item]
            self._parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Always attach larger lexicographic root under smaller root for order independence.
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb

    def canonical_groups(self) -> dict[str, str]:
        """Return {subject_id -> canonical_group_id} where canonical ID is min(component)."""
        members: dict[str, list[str]] = defaultdict(list)
        for item in self._parent:
            members[self.find(item)].append(item)
        out: dict[str, str] = {}
        for comp in members.values():
            canon = min(comp)
            for item in comp:
                out[item] = canon
        return out


def _resolve_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute() or p.exists():
        return p
    candidate = resolve_repo_root() / p
    return candidate if candidate.exists() else p


def _iter_attack_specs(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Flatten YAML attack definitions (warping + latent families) into a uniform list."""
    specs: list[dict[str, str]] = []
    attacks_cfg = cfg["hqreenact"]["attacks"]
    for family, entries in attacks_cfg.items():
        for entry in entries:
            specs.append(
                {
                    "name": str(entry["name"]),
                    "family": str(family),
                    "fake_dir": str(entry["fake_dir"]),
                    "real_dir": str(entry["real_dir"]),
                }
            )
    return specs


def _allocate_counts(total: int, fractions: dict[str, float]) -> dict[str, int]:
    """Allocate integer train/val/test counts summing exactly to ``total`` (largest remainder)."""
    keys = ["train", "val", "test"]
    weights = np.array([float(fractions[k]) for k in keys], dtype=np.float64)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(f"Invalid split_fractions: {fractions}")
    weights = weights / weights.sum()
    exact = weights * total
    floors = np.floor(exact).astype(int)
    remainder = int(total - floors.sum())
    if remainder > 0:
        order = np.argsort(-(exact - floors), kind="stable")
        for idx in order[:remainder]:
            floors[idx] += 1
    return {k: int(floors[i]) for i, k in enumerate(keys)}


# ==============================================================================
# 2. HQReenact Disk Scanner & Zero-Leakage Subject Splitting
# ==============================================================================


def scan_hqreenact(
    config_path: str | Path = "configs/datasets.yaml",
    fake_root: str | Path | None = None,
    real_root: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Scan HQReenact ``not_upscaled`` fake and ``real_256`` folders into a deterministic catalog."""
    cfg = config if config is not None else load_yaml_config(config_path)
    f_root = _resolve_path(fake_root if fake_root is not None else cfg["hqreenact"]["fake_root"])
    r_root = _resolve_path(real_root if real_root is not None else cfg["hqreenact"]["real_root"])

    rows: list[dict[str, Any]] = []
    for spec in _iter_attack_specs(cfg):
        attack = spec["name"]
        family = spec["family"]

        # Scan fake images (XXXXX_to_YYYYY.png) using os.scandir to avoid extra stat syscalls.
        atk_fake_dir = f_root / spec["fake_dir"]
        if atk_fake_dir.is_dir():
            with os.scandir(atk_fake_dir) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    m = FAKE_NAME_RE.match(entry.name)
                    if not m:
                        continue
                    source_id, target_id = m.group(1), m.group(2)
                    rows.append(
                        {
                            "path": Path(entry.path).as_posix(),
                            "label": 1,
                            "attack": attack,
                            "family": family,
                            "source_id": source_id,
                            "target_id": target_id,
                            "subject_group": "",
                            "split": "",
                            "pair_id": "",
                            "is_paired_real": False,
                            "paired_real_path": "",
                        }
                    )

        # Scan real images (YYYYY.png) — every real in real_256 corresponds to a driving ID YYYYY.
        atk_real_dir = r_root / spec["real_dir"]
        if atk_real_dir.is_dir():
            with os.scandir(atk_real_dir) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    m = REAL_NAME_RE.match(entry.name)
                    if not m:
                        continue
                    target_id = m.group(1)
                    rows.append(
                        {
                            "path": Path(entry.path).as_posix(),
                            "label": 0,
                            "attack": attack,
                            "family": family,
                            "source_id": "",
                            "target_id": target_id,
                            "subject_group": "",
                            "split": "",
                            "pair_id": "",
                            "is_paired_real": False,
                            "paired_real_path": "",
                        }
                    )

    if not rows:
        raise FileNotFoundError(
            f"No HQReenact images found under fake_root={f_root} and real_root={r_root}."
        )

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    # Stable sort makes downstream sampling 100% independent of filesystem inode order.
    df = df.sort_values(
        by=["attack", "label", "source_id", "target_id", "path"], kind="mergesort"
    ).reset_index(drop=True)
    return df


def verify_zero_subject_leakage(df: pd.DataFrame) -> dict[str, int]:
    """Assert zero FFHQ subject leakage across train/val/test on BOTH source and target IDs.

    Verifies 4 strict conditions across every pair of splits (train/val, train/test, val/test):
      1. Zero shared ``source_id`` (XXXXX).
      2. Zero shared ``target_id`` (YYYYY).
      3. Zero cross-role overlap (an ID appearing as source in one split and target in another).
      4. Zero shared ``subject_group`` connected components.
    """
    if df.empty:
        return {"train": 0, "val": 0, "test": 0}

    splits = [s for s in ("train", "val", "test") if (df["split"] == s).any()]
    source_sets: dict[str, set[str]] = {}
    target_sets: dict[str, set[str]] = {}
    all_sets: dict[str, set[str]] = {}
    group_sets: dict[str, set[str]] = {}

    for s in splits:
        sub = df[df["split"] == s]
        src = {v for v in sub["source_id"].astype(str) if v}
        tgt = {v for v in sub["target_id"].astype(str) if v}
        grp = {v for v in sub["subject_group"].astype(str) if v}
        source_sets[s] = src
        target_sets[s] = tgt
        all_sets[s] = src | tgt
        group_sets[s] = grp

    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            src_leak = source_sets[s1] & source_sets[s2]
            if src_leak:
                raise ValueError(
                    f"Source ID leakage between {s1} and {s2}: {len(src_leak)} IDs "
                    f"(e.g. {sorted(src_leak)[:5]})"
                )
            tgt_leak = target_sets[s1] & target_sets[s2]
            if tgt_leak:
                raise ValueError(
                    f"Target ID leakage between {s1} and {s2}: {len(tgt_leak)} IDs "
                    f"(e.g. {sorted(tgt_leak)[:5]})"
                )
            any_leak = all_sets[s1] & all_sets[s2]
            if any_leak:
                raise ValueError(
                    f"Cross-role FFHQ subject ID leakage between {s1} and {s2}: {len(any_leak)} IDs "
                    f"(e.g. {sorted(any_leak)[:5]})"
                )
            grp_leak = group_sets[s1] & group_sets[s2]
            if grp_leak:
                raise ValueError(
                    f"Subject group leakage between {s1} and {s2}: {len(grp_leak)} groups "
                    f"(e.g. {sorted(grp_leak)[:5]})"
                )

    return {s: len(all_sets.get(s, set())) for s in ("train", "val", "test")}


def assign_subject_splits(
    df: pd.DataFrame,
    split_fractions: dict[str, float] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign deterministic zero-leakage ``train / val / test`` splits via connected components.

    Every fake row links ``source_id`` (XXXXX) and ``target_id`` (YYYYY) via Union-Find so
    all images sharing ANY identity (transitively) land in the exact same split.
    """
    fracs = split_fractions or {"train": 0.70, "val": 0.15, "test": 0.15}
    out = df.copy()
    uf = _UnionFind()

    src_vals = out["source_id"].astype(str).tolist()
    tgt_vals = out["target_id"].astype(str).tolist()
    for s_id, t_id in zip(src_vals, tgt_vals):
        if s_id and t_id:
            uf.union(s_id, t_id)
        elif s_id:
            uf.add(s_id)
        elif t_id:
            uf.add(t_id)
        else:
            raise ValueError("Manifest row is missing both source_id and target_id.")

    canon_map = uf.canonical_groups()
    groups = [canon_map[s_id or t_id] for s_id, t_id in zip(src_vals, tgt_vals)]
    out["subject_group"] = groups

    # Stratify connected components by their primary attack so all 6 attacks keep 70/15/15 balance.
    comp_attacks: dict[str, set[str]] = defaultdict(set)
    for grp, atk in zip(groups, out["attack"].astype(str).tolist()):
        comp_attacks[grp].add(atk)

    stratum_to_comps: dict[str, list[str]] = defaultdict(list)
    for grp, atks in comp_attacks.items():
        primary_atk = min(atks)
        stratum_to_comps[primary_atk].append(grp)

    rng = np.random.default_rng(seed)
    group_to_split: dict[str, str] = {}
    for stratum in sorted(stratum_to_comps):
        comps = sorted(stratum_to_comps[stratum])
        order = rng.permutation(len(comps))
        shuffled = [comps[i] for i in order]
        counts = _allocate_counts(len(shuffled), fracs)
        n_tr = counts["train"]
        n_va = counts["val"]
        for g in shuffled[:n_tr]:
            group_to_split[g] = "train"
        for g in shuffled[n_tr : n_tr + n_va]:
            group_to_split[g] = "val"
        for g in shuffled[n_tr + n_va :]:
            group_to_split[g] = "test"

    out["split"] = [group_to_split[g] for g in groups]
    verify_zero_subject_leakage(out)
    return out


def _sample_bucket_indices(
    bucket_df: pd.DataFrame,
    n_target: int,
    rng: np.random.Generator,
    preferred_groups: set[str] | None = None,
) -> list[int]:
    """Deterministically sample ``n_target`` row indices from a single (attack, label, split) bucket."""
    if len(bucket_df) < n_target:
        raise ValueError(
            f"Requested {n_target} samples from bucket, but only {len(bucket_df)} are available."
        )
    if n_target == 0:
        return []

    ordered = bucket_df.sort_values(
        by=["subject_group", "source_id", "target_id", "path"], kind="mergesort"
    )
    if preferred_groups:
        # Prefer reals sharing subject_group with sampled fakes inside the SAME split so dev
        # faithfully mirrors full HQReenact's driving-face structure (still 0 cross-split leakage).
        pref_mask = ordered["subject_group"].isin(preferred_groups)
        pref_idx = ordered.index[pref_mask].to_numpy()
        other_idx = ordered.index[~pref_mask].to_numpy()
        if len(pref_idx) >= n_target:
            chosen = rng.choice(pref_idx, size=n_target, replace=False)
            return [int(i) for i in sorted(chosen)]
        rem = n_target - len(pref_idx)
        chosen_other = rng.choice(other_idx, size=rem, replace=False)
        return [int(i) for i in sorted(np.concatenate([pref_idx, chosen_other]))]

    all_idx = ordered.index.to_numpy()
    chosen = rng.choice(all_idx, size=n_target, replace=False)
    return [int(i) for i in sorted(chosen)]


# ==============================================================================
# 3. Optional Phase 4 Paired Training Builder (GenD Sec. 4.4, Train Fakes Only)
# ==============================================================================


def _index_ffhq_files(ffhq_root: Path) -> dict[str, Path]:
    """Recursively index public FFHQ images keyed by filename stem (e.g. ``00000``)."""
    if not ffhq_root.is_dir():
        raise FileNotFoundError(f"FFHQ root directory not found: {ffhq_root}")
    index: dict[str, Path] = {}
    for p in sorted(ffhq_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            index.setdefault(p.stem, p)
    return index


def build_paired_train_manifest(
    df: pd.DataFrame,
    ffhq_root: str | Path | None = None,
    config_path: str | Path = "configs/datasets.yaml",
    config: dict[str, Any] | None = None,
    replace_train_reals: bool = True,
    require_all: bool = False,
) -> pd.DataFrame:
    """Attach paired FFHQ reals (``XXXXX.png``) for **train fakes only** (GenD Sec. 4.4).

    Guarantees:
      - Validation and test rows are NEVER modified and remain strictly subject-disjoint
        using original ``data/real_256/`` images.
      - When ``replace_train_reals=True``, unpaired training reals are replaced 1:1 by
        the exact FFHQ ``XXXXX.png`` counterparts sharing ``pair_id == source_id``.
      - Asserts zero subject leakage across ``train / val / test`` after pairing.
    """
    cfg = config if config is not None else load_yaml_config(config_path)
    root_val = (
        ffhq_root
        if ffhq_root is not None
        else os.environ.get("DFG_FFHQ_ROOT", cfg["paths"]["ffhq_256_root"])
    )
    ffhq_path = _resolve_path(root_val)
    ffhq_index = _index_ffhq_files(ffhq_path)

    out = df.copy()
    verify_zero_subject_leakage(out)

    # Guardrail: no FFHQ source ID matched in train may ever exist in val or test.
    val_test = out[out["split"].isin(["val", "test"])]
    protected_ids = {v for v in val_test["source_id"].astype(str) if v} | {
        v for v in val_test["target_id"].astype(str) if v
    }

    train_fakes = out[(out["split"] == "train") & (out["label"] == 1)].copy()
    matched_fake_indices: list[int] = []
    paired_real_rows: list[dict[str, Any]] = []
    missing_ids: list[str] = []

    for idx, row in train_fakes.iterrows():
        src_id = str(row["source_id"])
        real_match = ffhq_index.get(src_id)
        if real_match is None:
            missing_ids.append(src_id)
            continue
        if src_id in protected_ids:
            raise ValueError(f"Paired FFHQ ID {src_id} would leak into val/test splits!")
        matched_fake_indices.append(int(idx))
        out.at[idx, "pair_id"] = src_id
        out.at[idx, "paired_real_path"] = real_match.as_posix()
        paired_real_rows.append(
            {
                "path": real_match.as_posix(),
                "label": 0,
                "attack": str(row["attack"]),
                "family": str(row["family"]),
                "source_id": src_id,
                "target_id": "",
                "subject_group": str(row["subject_group"]),
                "split": "train",
                "pair_id": src_id,
                "is_paired_real": True,
                "paired_real_path": "",
            }
        )

    if require_all and missing_ids:
        raise FileNotFoundError(
            f"Missing {len(missing_ids)} paired FFHQ reals in {ffhq_path} "
            f"(e.g. {missing_ids[:5]})"
        )

    if not replace_train_reals:
        verify_zero_subject_leakage(out)
        return out

    val_test_df = out[out["split"].isin(["val", "test"])].copy()
    matched_fakes_df = out.loc[matched_fake_indices].copy()
    paired_reals_df = pd.DataFrame(paired_real_rows, columns=MANIFEST_COLUMNS)

    combined = pd.concat([matched_fakes_df, paired_reals_df, val_test_df], ignore_index=True)
    combined = combined.sort_values(
        by=["split", "attack", "pair_id", "label", "path"], kind="mergesort"
    ).reset_index(drop=True)
    verify_zero_subject_leakage(combined)
    return combined


# ==============================================================================
# 4. Deterministic Stratified Subset Builder (fast_debug / dev / full)
# ==============================================================================


def build_subset_manifest(
    subset: str = "dev",
    config_path: str | Path = "configs/datasets.yaml",
    fake_root: str | Path | None = None,
    real_root: str | Path | None = None,
    catalog: pd.DataFrame | None = None,
    seed: int | None = None,
    n_fake_per_attack: int | None = None,
    n_real_per_attack: int | None = None,
    paired_ffhq_root: str | Path | None = None,
    paired_mode: bool = False,
    require_all_paired: bool = False,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a deterministic stratified HQReenact subset manifest with zero subject leakage.

    Returns ``(subset_df, full_split_df)`` so callers can immediately compare the sampled subset
    against the full ~70k population via ``check_subset_representativeness``.
    """
    cfg = config if config is not None else load_yaml_config(config_path)
    subsets_cfg = cfg["hqreenact"]["subsets"]
    if subset not in subsets_cfg:
        raise ValueError(
            f"Unknown subset '{subset}'. Expected one of {sorted(subsets_cfg.keys())}."
        )

    effective_seed = int(seed if seed is not None else cfg["hqreenact"].get("seed", 42))
    split_fractions = cfg["hqreenact"]["split_fractions"]

    preset = subsets_cfg[subset]
    n_fake = preset["n_fake_per_attack"] if n_fake_per_attack is None else n_fake_per_attack
    n_real = preset["n_real_per_attack"] if n_real_per_attack is None else n_real_per_attack

    base_catalog = (
        catalog.copy()
        if catalog is not None
        else scan_hqreenact(
            config_path=config_path,
            fake_root=fake_root,
            real_root=real_root,
            config=cfg,
        )
    )
    # Assign connected-component splits on the FULL catalog first so ANY sampled subset is leak-free.
    full_split_df = assign_subject_splits(
        base_catalog, split_fractions=split_fractions, seed=effective_seed
    )

    if n_fake is None and n_real is None:
        subset_df = full_split_df.copy()
    else:
        rng = np.random.default_rng(effective_seed + 1009)
        selected_indices: list[int] = []
        attacks = sorted(full_split_df["attack"].unique())

        for atk in attacks:
            atk_df = full_split_df[full_split_df["attack"] == atk]
            fake_targets = (
                _allocate_counts(int(n_fake), split_fractions) if n_fake is not None else None
            )
            real_targets = (
                _allocate_counts(int(n_real), split_fractions) if n_real is not None else None
            )

            for sp in ("train", "val", "test"):
                sp_fake = atk_df[(atk_df["split"] == sp) & (atk_df["label"] == 1)]
                sp_real = atk_df[(atk_df["split"] == sp) & (atk_df["label"] == 0)]

                if fake_targets is None:
                    f_idx = sp_fake.index.tolist()
                else:
                    f_idx = _sample_bucket_indices(sp_fake, fake_targets[sp], rng)

                preferred_groups = set(full_split_df.loc[f_idx, "subject_group"].tolist())
                if real_targets is None:
                    r_idx = sp_real.index.tolist()
                else:
                    r_idx = _sample_bucket_indices(
                        sp_real,
                        real_targets[sp],
                        rng,
                        preferred_groups=preferred_groups,
                    )

                selected_indices.extend(f_idx)
                selected_indices.extend(r_idx)

        subset_df = full_split_df.loc[sorted(selected_indices)].reset_index(drop=True)

    subset_df = subset_df.sort_values(
        by=["split", "attack", "label", "source_id", "target_id", "path"], kind="mergesort"
    ).reset_index(drop=True)
    verify_zero_subject_leakage(subset_df)

    if paired_mode or paired_ffhq_root is not None:
        subset_df = build_paired_train_manifest(
            subset_df,
            ffhq_root=paired_ffhq_root,
            config_path=config_path,
            config=cfg,
            replace_train_reals=True,
            require_all=require_all_paired,
        )

    return subset_df, full_split_df


# ==============================================================================
# 5. Lightweight Statistical Representativeness Check (Subset vs. Full Pool)
# ==============================================================================


def _compute_image_lowlevel_stats(path: str | Path, image_size: int = 224) -> dict[str, float]:
    """Compute grayscale luminance (mean), contrast (std), lap_var, and hf_ratio for one image."""
    with Image.open(path) as im:
        g = im.convert("L")
        if g.size != (image_size, image_size):
            g = g.resize((image_size, image_size), Image.Resampling.BICUBIC)
        a = np.asarray(g, dtype=np.float64)

    lap = -4.0 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    centered = a - a.mean()
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    yy, xx = np.indices((image_size, image_size))
    radius = np.hypot(yy - image_size // 2, xx - image_size // 2)
    hf_ratio = float(power[radius >= image_size // 4].sum() / (power.sum() + 1e-12))

    return {
        "luminance": float(a.mean()),
        "contrast": float(a.std()),
        "lap_var": float(lap.var()),
        "hf_ratio": hf_ratio,
    }


def _stratified_stat_sample(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    """Draw a deterministic stratified sample across (attack, label) for fast low-level stats."""
    if len(df) <= sample_size:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = list(df.groupby(["attack", "label"], sort=True))
    per_group = max(1, sample_size // max(len(groups), 1))
    picked: list[int] = []
    for _, grp in groups:
        k = min(per_group, len(grp))
        idx = grp.sort_values("path").index.to_numpy()
        chosen = rng.choice(idx, size=k, replace=False)
        picked.extend(int(i) for i in chosen)
    return df.loc[sorted(picked)].reset_index(drop=True)


def check_subset_representativeness(
    subset_df: pd.DataFrame,
    full_df: pd.DataFrame,
    sample_size: int = 240,
    image_size: int = 224,
    seed: int = 42,
    compute_image_stats: bool = True,
    root_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare a sampled subset (e.g. ``dev``) against the full ~70k HQReenact pool."""
    sub_fake_ratio = float((subset_df["label"] == 1).mean())
    full_fake_ratio = float((full_df["label"] == 1).mean())

    attacks = sorted(set(full_df["attack"].unique()) | set(subset_df["attack"].unique()))
    per_attack: dict[str, dict[str, float | int]] = {}
    max_atk_diff = 0.0
    for atk in attacks:
        s_cnt = int((subset_df["attack"] == atk).sum())
        f_cnt = int((full_df["attack"] == atk).sum())
        s_frac = s_cnt / max(len(subset_df), 1)
        f_frac = f_cnt / max(len(full_df), 1)
        diff = abs(s_frac - f_frac)
        max_atk_diff = max(max_atk_diff, diff)
        per_attack[atk] = {
            "subset_count": s_cnt,
            "subset_frac": round(s_frac, 6),
            "full_count": f_cnt,
            "full_frac": round(f_frac, 6),
            "abs_diff": round(diff, 6),
        }

    split_balance: dict[str, dict[str, float | int]] = {}
    for sp in ("train", "val", "test"):
        s_cnt = int((subset_df["split"] == sp).sum())
        f_cnt = int((full_df["split"] == sp).sum())
        s_frac = s_cnt / max(len(subset_df), 1)
        f_frac = f_cnt / max(len(full_df), 1)
        split_balance[sp] = {
            "subset_count": s_cnt,
            "subset_frac": round(s_frac, 6),
            "full_count": f_cnt,
            "full_frac": round(f_frac, 6),
            "abs_diff": round(abs(s_frac - f_frac), 6),
        }

    report: dict[str, Any] = {
        "subset_size": int(len(subset_df)),
        "full_size": int(len(full_df)),
        "class_balance": {
            "subset_fake_ratio": round(sub_fake_ratio, 6),
            "full_fake_ratio": round(full_fake_ratio, 6),
            "abs_diff": round(abs(sub_fake_ratio - full_fake_ratio), 6),
        },
        "per_attack": per_attack,
        "max_attack_frac_diff": round(max_atk_diff, 6),
        "split_balance": split_balance,
        "image_stats": {},
    }

    if compute_image_stats:
        base_root = Path(root_dir) if root_dir is not None else None

        def _resolve_img(p_str: str) -> Path:
            p = Path(p_str)
            if p.is_absolute() or p.exists():
                return p
            if base_root is not None:
                return base_root / p
            return resolve_repo_root() / p

        sub_sample = _stratified_stat_sample(subset_df, sample_size, seed=seed)
        full_sample = _stratified_stat_sample(full_df, sample_size, seed=seed + 7919)

        sub_rows = [
            {**_compute_image_lowlevel_stats(_resolve_img(r.path), image_size), "label": int(r.label)}
            for r in sub_sample.itertuples()
        ]
        full_rows = [
            {**_compute_image_lowlevel_stats(_resolve_img(r.path), image_size), "label": int(r.label)}
            for r in full_sample.itertuples()
        ]
        sub_stats_df = pd.DataFrame(sub_rows)
        full_stats_df = pd.DataFrame(full_rows)

        metrics = ("luminance", "contrast", "lap_var", "hf_ratio")
        img_stats_report: dict[str, dict[str, Any]] = {}
        for scope_name, label_filter in (("overall", None), ("real", 0), ("fake", 1)):
            s_part = (
                sub_stats_df
                if label_filter is None
                else sub_stats_df[sub_stats_df["label"] == label_filter]
            )
            f_part = (
                full_stats_df
                if label_filter is None
                else full_stats_df[full_stats_df["label"] == label_filter]
            )
            scope_metrics: dict[str, dict[str, float]] = {}
            for m in metrics:
                sv = s_part[m].to_numpy(dtype=np.float64)
                fv = f_part[m].to_numpy(dtype=np.float64)
                pooled_std = float(np.sqrt(0.5 * (sv.var() + fv.var())) + 1e-12)
                smd = float(abs(sv.mean() - fv.mean()) / pooled_std)
                ks = ks_2samp(sv, fv)
                scope_metrics[m] = {
                    "subset_mean": round(float(sv.mean()), 4),
                    "subset_std": round(float(sv.std()), 4),
                    "subset_median": round(float(np.median(sv)), 4),
                    "full_mean": round(float(fv.mean()), 4),
                    "full_std": round(float(fv.std()), 4),
                    "full_median": round(float(np.median(fv)), 4),
                    "std_mean_diff": round(smd, 4),
                    "ks_stat": round(float(ks.statistic), 4),
                    "ks_pvalue": round(float(ks.pvalue), 4),
                }
            img_stats_report[scope_name] = scope_metrics
        report["image_stats"] = img_stats_report
        report["image_stats_sample_sizes"] = {
            "subset": int(len(sub_sample)),
            "full": int(len(full_sample)),
        }

    balance_ok = report["class_balance"]["abs_diff"] <= 0.02
    attack_ok = report["max_attack_frac_diff"] <= 0.02
    stats_ok = True
    if compute_image_stats and "overall" in report["image_stats"]:
        stats_ok = all(
            v["std_mean_diff"] <= 0.35 for v in report["image_stats"]["overall"].values()
        )
    report["passed"] = bool(balance_ok and attack_ok and stats_ok)
    return report


def format_representativeness_report(report: dict[str, Any]) -> str:
    """Format a concise human-readable summary of ``check_subset_representativeness``."""
    lines = [
        f"Representativeness Check (subset={report['subset_size']} vs full={report['full_size']}) "
        f"-> {'PASS' if report['passed'] else 'WARN'}",
        (
            f"  Class fake ratio    : subset={report['class_balance']['subset_fake_ratio']:.4f} "
            f"vs full={report['class_balance']['full_fake_ratio']:.4f} "
            f"(diff={report['class_balance']['abs_diff']:.4f})"
        ),
        f"  Max attack frac diff: {report['max_attack_frac_diff']:.4f}",
    ]
    if report.get("image_stats"):
        lines.append("  Low-level image stats (overall subset vs full sample):")
        for metric, vals in report["image_stats"]["overall"].items():
            lines.append(
                f"    {metric:10s}: sub={vals['subset_mean']:8.3f}±{vals['subset_std']:7.3f} | "
                f"full={vals['full_mean']:8.3f}±{vals['full_std']:7.3f} | "
                f"SMD={vals['std_mean_diff']:.3f} | KS={vals['ks_stat']:.3f} (p={vals['ks_pvalue']:.3f})"
            )
    return "\n".join(lines)


# ==============================================================================
# 6. Cross-Generator Evaluation Protocols (one_to_five, nested_loao, cross_family)
# ==============================================================================


def get_protocol_folds(
    protocol: Literal["one_to_five", "nested_loao", "cross_family", "multi_family_hq"],
    config_path: str | Path = "configs/datasets.yaml",
    config: dict[str, Any] | None = None,
    exclude_val_from_one_to_five_test: bool = False,
) -> list[ProtocolFold]:
    """Return official folds for ``one_to_five``, ``nested_loao``, ``cross_family``, or ``multi_family_hq``."""
    cfg = config if config is not None else load_yaml_config(config_path)
    all_attacks = sorted(spec["name"] for spec in _iter_attack_specs(cfg))
    all_set = set(all_attacks)
    protocols_cfg = cfg["protocols"]

    if protocol == "one_to_five":
        val_map = protocols_cfg["one_to_five"]["default_val_attack"]
        folds: list[ProtocolFold] = []
        for train_atk in all_attacks:
            val_atk = str(val_map[train_atk])
            if val_atk == train_atk or val_atk not in all_set:
                raise ValueError(f"Invalid one_to_five val attack '{val_atk}' for '{train_atk}'.")
            excluded = {train_atk, val_atk} if exclude_val_from_one_to_five_test else {train_atk}
            test_atks = tuple(sorted(all_set - excluded))
            folds.append(
                ProtocolFold(
                    protocol="one_to_five",
                    fold_name=f"train_{train_atk}",
                    train_attacks=(train_atk,),
                    val_attacks=(val_atk,),
                    test_attacks=test_atks,
                )
            )
        return folds

    if protocol == "nested_loao":
        val_map = protocols_cfg["nested_loao"]["val_attack_per_test"]
        folds = []
        for test_atk in all_attacks:
            val_atk = str(val_map[test_atk])
            if val_atk == test_atk or val_atk not in all_set:
                raise ValueError(f"Invalid nested_loao val attack '{val_atk}' for '{test_atk}'.")
            train_atks = tuple(sorted(all_set - {test_atk, val_atk}))
            folds.append(
                ProtocolFold(
                    protocol="nested_loao",
                    fold_name=f"test_{test_atk}",
                    train_attacks=train_atks,
                    val_attacks=(val_atk,),
                    test_attacks=(test_atk,),
                )
            )
        return folds

    if protocol == "cross_family":
        cf_cfg = protocols_cfg["cross_family"]
        folds = []
        for name in ("warping_to_latent", "latent_to_warping"):
            entry = cf_cfg[name]
            tr = tuple(entry["train_attacks"])
            va = tuple(entry["val_attacks"])
            te = tuple(entry["test_attacks"])
            if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
                raise ValueError(f"Cross-family fold '{name}' has overlapping attacks.")
            folds.append(
                ProtocolFold(
                    protocol="cross_family",
                    fold_name=name,
                    train_attacks=tr,
                    val_attacks=va,
                    test_attacks=te,
                )
            )
        return folds

    if protocol == "multi_family_hq":
        val_atk = "LIA" if "LIA" in all_set else all_attacks[-1]
        train_atks = tuple(sorted(all_set - {val_atk}))
        return [
            ProtocolFold(
                protocol="multi_family_hq",
                fold_name="all_5_to_lia",
                train_attacks=train_atks,
                val_attacks=(val_atk,),
                test_attacks=(val_atk,),
            )
        ]

    raise ValueError(
        f"Unknown protocol '{protocol}'. Expected 'one_to_five', 'nested_loao', 'cross_family', or 'multi_family_hq'."
    )


def get_fold_masks(
    df: pd.DataFrame,
    fold: ProtocolFold,
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
) -> dict[str, np.ndarray]:
    """Return mutually disjoint boolean masks ``{'train', 'val', 'test'}`` for a protocol fold.

    - ``matched_attack`` (default): selects both fakes and reals from the fold's attack subset
      in each split (keeps exact 50/50 fake/real balance).
    - ``all_split``: selects fakes from the fold's attack subset plus ALL reals in that split.
    """
    split_col = df["split"].to_numpy()
    attack_col = df["attack"].to_numpy()
    label_col = df["label"].to_numpy()

    def _mask_for(split_name: str, attacks: tuple[str, ...]) -> np.ndarray:
        in_split = split_col == split_name
        in_atk = np.isin(attack_col, attacks)
        if real_policy == "matched_attack":
            return in_split & in_atk
        if real_policy == "all_split":
            return in_split & ((label_col == 0) | in_atk)
        raise ValueError(f"Unknown real_policy '{real_policy}'.")

    m_train = _mask_for("train", fold.train_attacks)
    m_val = _mask_for("val", fold.val_attacks)
    m_test = _mask_for("test", fold.test_attacks)

    assert not np.any(m_train & m_val), "Train and val fold masks overlap!"
    assert not np.any(m_train & m_test), "Train and test fold masks overlap!"
    assert not np.any(m_val & m_test), "Val and test fold masks overlap!"
    return {"train": m_train, "val": m_val, "test": m_test}


def get_attack_eval_mask(
    df: pd.DataFrame,
    attack: str,
    split: Literal["val", "test"] = "test",
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
) -> np.ndarray:
    """Return boolean mask for evaluating one target attack (e.g. a single cell of the 6x6 matrix)."""
    in_split = df["split"].to_numpy() == split
    in_atk = df["attack"].to_numpy() == attack
    if real_policy == "matched_attack":
        return in_split & in_atk
    if real_policy == "all_split":
        return in_split & ((df["label"].to_numpy() == 0) | in_atk)
    raise ValueError(f"Unknown real_policy '{real_policy}'.")


def apply_protocol_fold(
    df: pd.DataFrame,
    fold: ProtocolFold,
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
) -> dict[str, pd.DataFrame]:
    """Slice a manifest into ``{'train': df_tr, 'val': df_va, 'test': df_te}`` for one fold."""
    masks = get_fold_masks(df, fold, real_policy=real_policy)
    return {k: df.loc[m].reset_index(drop=True) for k, m in masks.items()}


# ==============================================================================
# 7. CSV Serialization & CLI Entrypoint
# ==============================================================================


def save_manifest(df: pd.DataFrame, path: str | Path) -> Path:
    """Save a manifest DataFrame to CSV, creating parent directories automatically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load a manifest CSV while preserving zero-padded string IDs (e.g. ``00000``)."""
    dtype_map = {col: str for col in _STRING_COLUMNS}
    df = pd.read_csv(path, dtype=dtype_map, keep_default_na=False)
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
    if "is_paired_real" in df.columns:
        df["is_paired_real"] = df["is_paired_real"].astype(str).str.lower().isin({"true", "1"})
    return df


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 1.1: Build zero-leakage stratified HQReenact manifests & verify protocols."
    )
    parser.add_argument(
        "--config",
        default="configs/datasets.yaml",
        help="Path to datasets YAML configuration (default: configs/datasets.yaml).",
    )
    parser.add_argument(
        "--subset",
        choices=["fast_debug", "dev", "full"],
        default="dev",
        help="Stratified subset preset (default: dev = 12,000 images).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: runs/step01_data_preparation/manifests/hqreenact_<subset>_zero_leakage_manifest.csv).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--paired-ffhq-root",
        default=None,
        help="Optional FFHQ 256x256 root directory to build paired train split (train fakes only).",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Enable paired train mode using DFG_FFHQ_ROOT / config ffhq_256_root.",
    )
    parser.add_argument(
        "--check-stats",
        action="store_true",
        help="Run statistical representativeness check vs. full ~70k pool.",
    )
    parser.add_argument(
        "--stats-sample-size",
        type=int,
        default=240,
        help="Number of images sampled per pool for low-level stats check (default: 240).",
    )
    parser.add_argument(
        "--stats-json",
        default=None,
        help="Path to save the representativeness report JSON.",
    )
    parser.add_argument(
        "--verify-protocols",
        action="store_true",
        help="Verify disjoint train/val/test masks for all 3 cross-generator protocols.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = load_yaml_config(args.config)
    subset_df, full_df = build_subset_manifest(
        subset=args.subset,
        config_path=args.config,
        seed=args.seed,
        paired_ffhq_root=args.paired_ffhq_root,
        paired_mode=args.paired,
        config=cfg,
    )

    step_runs_dir = Path(cfg["paths"]["runs_root"]) / "step01_data_preparation"
    suffix = f"{args.subset}_paired" if (args.paired or args.paired_ffhq_root) else args.subset
    out_csv = (
        Path(args.output)
        if args.output
        else step_runs_dir / "manifests" / f"hqreenact_{suffix}_zero_leakage_manifest.csv"
    )
    save_manifest(subset_df, out_csv)

    leak_summary = verify_zero_subject_leakage(subset_df)
    print(f"[Step 1.1 OK] Saved {args.subset} manifest ({len(subset_df)} rows) -> {out_csv}")
    print(f"[Step 1.1 OK] Zero subject leakage verified (unique IDs/split: {leak_summary})")
    print("\nAttack x Split:")
    print(pd.crosstab(subset_df["attack"], subset_df["split"]).to_string())
    print("\nSplit x Label (0=real, 1=fake):")
    print(pd.crosstab(subset_df["split"], subset_df["label"]).to_string())

    if args.verify_protocols:
        print("\nCross-Generator Protocol Disjointness Verification:")
        for proto in ("one_to_five", "nested_loao", "cross_family"):
            folds = get_protocol_folds(proto, config=cfg)
            for fold in folds:
                masks = get_fold_masks(subset_df, fold, real_policy="matched_attack")
                assert masks["train"].any() and masks["val"].any() and masks["test"].any()
            print(f"  [OK] {proto:14s}: {len(folds)} folds verified (0 row/attack/ID overlap)")

    if args.check_stats:
        report = check_subset_representativeness(
            subset_df,
            full_df,
            sample_size=args.stats_sample_size,
            image_size=int(cfg["hqreenact"].get("image_size", 224)),
            seed=int(args.seed if args.seed is not None else cfg["hqreenact"].get("seed", 42)),
        )
        print("\n" + format_representativeness_report(report))
        stats_path = (
            Path(args.stats_json)
            if args.stats_json
            else step_runs_dir / "reports" / f"hqreenact_{suffix}_representativeness_report.json"
        )
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Step 1.1 OK] Saved representativeness report -> {stats_path}")


if __name__ == "__main__":
    main()
