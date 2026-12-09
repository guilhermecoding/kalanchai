"""Leakage-free, group-aware multi-label dataset loading and floral ROI DataLoaders."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torch.utils.data import DataLoader

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_eval_transform, build_train_transform, compute_md5
from bean_disease.data.inspection import IMAGE_EXTENSIONS, norm_label
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER
from kalanchoe_ai.segmentation import IsolateFlowerROI

logger = logging.getLogger("kalanchoe_ai")


def parse_label_list(raw_labels: Any, fallback_label: str, allowed_classes: list[str]) -> list[str]:
    """Parse pipe- or comma-separated multi-label string into sorted valid class IDs."""
    text = "" if raw_labels is None or (isinstance(raw_labels, float) and np.isnan(raw_labels)) else str(raw_labels)
    tokens = [norm_label(t) for t in text.replace(",", "|").split("|") if t.strip()]
    valid = [t for t in tokens if t in allowed_classes]
    if not valid and fallback_label in allowed_classes:
        valid = [fallback_label]
    return sorted(set(valid))


class IsolatedFlowerDataset(torch.utils.data.Dataset):
    """Dataset that isolates floral ROI(s) once (removing pot & background) before transforms.

    Supports both multi-label (`multilabel=True`, returns float32 binary target vector)
    and single-label (`multilabel=False`, returns int class index).
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        transform,
        classes: list[str],
        use_flower_roi: bool = True,
        multilabel: bool = True,
    ) -> None:
        self.paths = frame["path"].tolist()
        self.transform = transform
        self.classes = list(classes)
        self.use_flower_roi = use_flower_roi
        self.multilabel = multilabel
        self._roi = IsolateFlowerROI() if use_flower_roi else None
        self._cache: dict[int, Image.Image] = {}

        if multilabel:
            class_to_idx = {c: i for i, c in enumerate(self.classes)}
            targets = np.zeros((len(frame), len(self.classes)), dtype=np.float32)
            for row_i, row_lbls in enumerate(frame["labels"].tolist()):
                for c in parse_label_list(row_lbls, "", self.classes):
                    targets[row_i, class_to_idx[c]] = 1.0
            self.targets_multi = targets
        else:
            self.labels_single = frame["y"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, Any]:
        img = self._cache.get(index)
        if img is None:
            with Image.open(self.paths[index]) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
            img = self._roi(rgb) if self._roi is not None else rgb
            img_copy = img.copy()
            img_copy.thumbnail((384, 384), Image.Resampling.BILINEAR)
            self._cache[index] = img_copy
            img = img_copy

        x = self.transform(img)
        if self.multilabel:
            return x, torch.from_numpy(self.targets_multi[index])
        return x, self.labels_single[index]


def load_kalanchoe_dataframe(
    dataset_dir: str | Path,
    metadata_csv: str | Path | None = None,
    allowed_classes: list[str] | None = None,
    val_frac: float = 0.18,
    test_frac: float = 0.18,
    seed: int = 42,
    fixed_test_index_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Index verified Kalanchoe images with multi-label annotations and leakage-free group splits."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Kalanchoe dataset directory not found: {root}")

    classes = list(allowed_classes) if allowed_classes else list(CANONICAL_COLOR_ORDER)

    meta_lookup: dict[str, dict[str, Any]] = {}
    if metadata_csv and Path(metadata_csv).exists():
        meta_df = pd.read_csv(metadata_csv)
        for row in meta_df.to_dict(orient="records"):
            if row.get("md5"):
                meta_lookup[str(row["md5"])] = row
            if row.get("path"):
                try:
                    meta_lookup[str(Path(str(row["path"])).resolve())] = row
                except Exception:
                    pass

    rows: list[dict[str, Any]] = []
    seen_md5: set[str] = set()
    corrupted = 0
    duplicates = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS or path.name.startswith("."):
            continue
        folder_label = norm_label(path.parent.name)
        if folder_label.startswith("_"):
            continue
        try:
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                w, h = rgb.size
            md5 = compute_md5(path)
        except (UnidentifiedImageError, OSError, ValueError):
            corrupted += 1
            continue

        if md5 in seen_md5:
            duplicates += 1
            continue
        seen_md5.add(md5)

        m = meta_lookup.get(md5) or meta_lookup.get(str(path.resolve())) or {}
        lbl_list = parse_label_list(m.get("labels"), folder_label, classes)
        if not lbl_list:
            continue

        primary_label = lbl_list[0] if len(lbl_list) == 1 else "mixed_colors"
        rows.append(
            {
                "path": str(path.resolve()),
                "label": primary_label,
                "labels": "|".join(lbl_list),
                "num_labels": len(lbl_list),
                "width": int(w),
                "height": int(h),
                "md5": md5,
                "group_id": str(m.get("group_id") or f"img_{md5[:10]}"),
                "author": str(m.get("author") or "Unknown"),
                "license": str(m.get("license") or "See catalog"),
                "page_url": str(m.get("page_url") or ""),
            }
        )

    if not rows:
        raise RuntimeError(f"No valid Kalanchoe images found in {root}")

    df = pd.DataFrame(rows)
    active_classes = [c for c in classes if any(c in s.split("|") for s in df["labels"])]
    class_to_idx = {c: i for i, c in enumerate(active_classes)}
    df["y"] = [class_to_idx[s.split("|")[0]] for s in df["labels"]]
    df["split"] = "train"

    # Optional locked independent test groups from a previous version so v(N) vs v(N-1)
    # is compared fairly on the EXACT same held-out test set without data leakage!
    locked_test_groups: set[str] = set()
    if fixed_test_index_csv and Path(fixed_test_index_csv).exists():
        prev_idx = pd.read_csv(fixed_test_index_csv)
        if {"split", "group_id"}.issubset(prev_idx.columns):
            locked_test_groups = set(prev_idx[prev_idx["split"] == "test"]["group_id"].astype(str))

    # Global group-aware stratified split: prioritize rare labels (like white & mixed_colors)
    # so every split gets fair coverage while guaranteeing ZERO group_id leakage across splits!
    label_freq = {c: sum(c in s.split("|") for s in df["labels"]) for c in active_classes}
    rng = np.random.default_rng(seed)

    group_buckets: dict[str, list[dict[str, Any]]] = {}
    for gid, grp in df.groupby("group_id"):
        if str(gid) in locked_test_groups:
            df.loc[grp.index, "split"] = "test"
            continue
        # Stratification bucket = rarest label present in the group (or "mixed_colors" if multi-label)
        all_lbls = set()
        for s in grp["labels"]:
            all_lbls.update(s.split("|"))
        rarest = min(all_lbls, key=lambda c: label_freq.get(c, 99999))
        bucket = f"mixed_{rarest}" if (grp["num_labels"] >= 2).any() else rarest
        group_buckets.setdefault(bucket, []).append({"group_id": gid, "indices": grp.index})

    for bucket_name, grp_list in sorted(group_buckets.items()):
        rng.shuffle(grp_list)
        n_groups = len(grp_list)
        if n_groups <= 1:
            continue
        if locked_test_groups:
            # Independent test set already anchored; allocate validation groups + small extra test share for brand-new rare classes
            n_val = max(1, int(round(n_groups * val_frac)))
            while n_val >= n_groups and n_val > 1:
                n_val -= 1
            val_gs = grp_list[:n_val]
            test_gs = []
            # If this bucket had <= 3 locked test images (e.g. expanded white class), also add 1-2 new test groups
            cur_test_in_bucket = int(
                sum(bucket_name in str(s).split("|") for s in df[df["split"] == "test"]["labels"])
            )
            if cur_test_in_bucket < 4 and (n_groups - n_val) >= 4:
                n_extra_test = min(2, max(1, int(round((n_groups - n_val) * 0.15))))
                test_gs = grp_list[n_val : n_val + n_extra_test]
        elif n_groups == 2:
            val_gs = [grp_list[0]]
            test_gs = []
        else:
            n_test = max(1, int(round(n_groups * test_frac)))
            n_val = max(1, int(round(n_groups * val_frac)))
            while n_test + n_val >= n_groups and n_val > 1:
                n_val -= 1
            while n_test + n_val >= n_groups and n_test > 1:
                n_test -= 1
            test_gs = grp_list[:n_test]
            val_gs = grp_list[n_test : n_test + n_val]

        for g in val_gs:
            df.loc[g["indices"], "split"] = "val"
        for g in test_gs:
            df.loc[g["indices"], "split"] = "test"

    # Strict zero-leakage assertion
    train_groups = set(df[df["split"] == "train"]["group_id"])
    val_groups = set(df[df["split"] == "val"]["group_id"])
    test_groups = set(df[df["split"] == "test"]["group_id"])
    assert train_groups.isdisjoint(val_groups), "Group leakage between train and val!"
    assert train_groups.isdisjoint(test_groups), "Group leakage between train and test!"
    assert val_groups.isdisjoint(test_groups), "Group leakage between val and test!"

    df = df.sort_values(["split", "labels", "path"]).reset_index(drop=True)

    presence_by_split = {
        s: {
            c: int(sum(c in lbls.split("|") for lbls in df[df["split"] == s]["labels"]))
            for c in active_classes
        }
        for s in ("train", "val", "test")
    }
    total_presence = {
        c: int(sum(c in lbls.split("|") for lbls in df["labels"]))
        for c in active_classes
    }
    multilabel_by_split = {
        s: int((df[df["split"] == s]["num_labels"] >= 2).sum())
        for s in ("train", "val", "test")
    }

    split_report = {
        "total_images": int(len(df)),
        "total_multilabel_images": int((df["num_labels"] >= 2).sum()),
        "corrupted_skipped": int(corrupted),
        "duplicates_skipped": int(duplicates),
        "classes": active_classes,
        "total_per_class": total_presence,
        "counts_by_split": presence_by_split,
        "multilabel_by_split": multilabel_by_split,
        "split_totals": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
        "unique_groups": int(df["group_id"].nunique()),
        "low_sample_classes": [c for c, n in total_presence.items() if n < 6],
    }
    return df, active_classes, split_report


def make_kalanchoe_dataloaders(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    classes: list[str],
    device: torch.device,
    use_flower_roi: bool = True,
    multilabel: bool = True,
) -> dict[str, DataLoader]:
    """Create reproducible train/val/test DataLoaders with multi-flower ROI isolation."""
    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)
    num_workers = cfg.resolved_num_workers()
    pin_memory = device.type == "cuda"

    loaders: dict[str, DataLoader] = {}
    for split_name, tf, is_train in (
        ("train", train_tf, True),
        ("val", eval_tf, False),
        ("test", eval_tf, False),
    ):
        split_df = df[df["split"] == split_name].reset_index(drop=True)
        dataset = IsolatedFlowerDataset(
            split_df,
            transform=tf,
            classes=classes,
            use_flower_roi=use_flower_roi,
            multilabel=multilabel,
        )
        batch_size = min(cfg.batch_size, max(1, len(dataset)))
        drop_last = bool(is_train and len(dataset) > batch_size and (len(dataset) % batch_size == 1))
        gen = torch.Generator()
        gen.manual_seed(cfg.seed)
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=gen,
        )
    return loaders
