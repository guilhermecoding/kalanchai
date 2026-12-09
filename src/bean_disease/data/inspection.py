"""Dataset indexing, integrity verification, deduplication, leakage prevention, and splitting."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from bean_disease.config import ExperimentConfig
from bean_disease.utils import write_json

logger = logging.getLogger("bean_disease")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


def norm_label(name: str) -> str:
    """Normalize folder class names to lowercase snake_case."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def compute_md5(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute exact byte-level MD5 digest for duplicate detection."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference perceptual hash (dHash) using only Pillow and NumPy."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def find_near_duplicates(
    df: pd.DataFrame,
    threshold: int = 4,
    max_pairs: int = 200,
) -> list[dict[str, Any]]:
    """Detect visually near-duplicate image pairs using 64-bit dHash Hamming distance."""
    if "dhash" not in df.columns or len(df) < 2:
        return []

    hashes = df["dhash"].tolist()
    paths = df["path"].tolist()
    splits = df["split"].tolist()
    labels = df["label"].tolist()
    md5s = df["md5"].tolist()

    pairs: list[dict[str, Any]] = []
    n = len(hashes)
    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if md5s[i] == md5s[j]:
                continue
            dist = _hamming_distance(hi, hashes[j])
            if dist <= threshold:
                pairs.append(
                    {
                        "path_a": paths[i],
                        "split_a": splits[i],
                        "label_a": labels[i],
                        "path_b": paths[j],
                        "split_b": splits[j],
                        "label_b": labels[j],
                        "hamming_distance": dist,
                        "cross_split": splits[i] != splits[j],
                    }
                )
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def _inspect_image(path: Path, compute_perceptual: bool) -> dict[str, Any] | None:
    """Validate image readability and extract metadata. Returns None if corrupted."""
    try:
        with Image.open(path) as im:
            fmt = im.format or path.suffix.lstrip(".").upper()
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
            width, height = rgb.size
            if width <= 0 or height <= 0:
                return None
            info: dict[str, Any] = {
                "width": int(width),
                "height": int(height),
                "format": str(fmt),
                "mode": str(im.mode),
                "file_size_bytes": int(path.stat().st_size),
                "md5": compute_md5(path),
            }
            if compute_perceptual:
                info["dhash"] = compute_dhash(rgb)
            return info
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None


def _carve_stratified(
    df: pd.DataFrame,
    src_split: str,
    dst_split: str,
    frac: float,
    seed: int,
) -> None:
    """Reassign a stratified fraction of rows from src_split to dst_split."""
    idx = df.index[df["split"] == src_split]
    labels = df.loc[idx, "label"]
    n_classes = labels.nunique()
    n_take = max(int(round(len(idx) * frac)), n_classes)
    if n_take >= len(idx):
        raise ValueError(
            f"Not enough samples in split '{src_split}' ({len(idx)}) to carve '{dst_split}' "
            f"with {n_classes} classes."
        )
    stratify = labels if labels.value_counts().min() >= 2 else None
    _, take = train_test_split(
        idx,
        test_size=n_take,
        stratify=stratify,
        random_state=seed,
    )
    df.loc[take, "split"] = dst_split


def _cap_split_stratified(df: pd.DataFrame, split: str, max_samples: int, seed: int) -> pd.DataFrame:
    """Deterministically cap a split to max_samples while preserving class balance."""
    split_df = df[df["split"] == split]
    if len(split_df) <= max_samples:
        return df

    other_df = df[df["split"] != split]
    n_classes = split_df["label"].nunique()
    effective_max = max(max_samples, n_classes)
    stratify = split_df["label"] if split_df["label"].value_counts().min() >= 2 else None
    keep_idx, _ = train_test_split(
        split_df.index,
        train_size=effective_max,
        stratify=stratify,
        random_state=seed,
    )
    return pd.concat([other_df, df.loc[keep_idx]], ignore_index=True)


def build_dataset_index(
    root: str | Path,
    cfg: ExperimentConfig,
    out_dir: str | Path | None = None,
    show_progress: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Scan, verify, deduplicate, split, and summarize an image classification dataset."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")

    candidate_files = [
        p
        for p in sorted(root_path.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.startswith(".")
        and "__macosx" not in {part.lower() for part in p.relative_to(root_path).parts}
    ]
    if not candidate_files:
        raise RuntimeError(f"No image files found under {root_path}")

    rows: list[dict[str, Any]] = []
    corrupted_files: list[str] = []
    skipped_unlabeled: list[str] = []

    iterator = tqdm(candidate_files, desc="Inspecting images", disable=not show_progress)
    for path in iterator:
        rel_dirs = [d.lower() for d in path.relative_to(root_path).parts[:-1]]
        if not rel_dirs:
            skipped_unlabeled.append(str(path))
            continue

        label = norm_label(path.parent.name)
        if label in SPLIT_ALIASES:
            raise ValueError(
                f"Image placed directly inside split directory without a class folder: {path}"
            )

        split = next(
            (SPLIT_ALIASES[d] for d in reversed(rel_dirs[:-1]) if d in SPLIT_ALIASES),
            None,
        )

        meta = _inspect_image(path, compute_perceptual=cfg.check_near_duplicates)
        if meta is None:
            corrupted_files.append(str(path))
            continue

        rows.append({"path": str(path), "label": label, "split": split, **meta})

    if not rows:
        raise RuntimeError(f"All discovered images under {root_path} were corrupted or invalid.")

    df = pd.DataFrame(rows)
    initial_valid_count = len(df)

    # Handle split presence
    no_splits = bool(df["split"].isna().all())
    ignored_outside_splits = 0
    if no_splits:
        logger.info("No predefined split folders detected -> creating stratified train/val/test.")
        df["split"] = "train"
    elif df["split"].isna().any():
        ignored_outside_splits = int(df["split"].isna().sum())
        logger.warning("Ignoring %d images located outside recognized split folders.", ignored_outside_splits)
        df = df[df["split"].notna()].reset_index(drop=True)

    # 1. Remove images with conflicting labels (same MD5, multiple labels)
    md5_label_counts = df.groupby("md5")["label"].nunique()
    conflicting_md5s = set(md5_label_counts[md5_label_counts > 1].index)
    removed_conflicting_rows = 0
    if conflicting_md5s:
        before = len(df)
        df = df[~df["md5"].isin(conflicting_md5s)].reset_index(drop=True)
        removed_conflicting_rows = before - len(df)
        logger.warning(
            "Removed %d rows (%d MD5 hashes) with conflicting class labels.",
            removed_conflicting_rows,
            len(conflicting_md5s),
        )

    # 2. Remove exact duplicates within the same split
    before_intra = len(df)
    df = df.drop_duplicates(["md5", "split"]).reset_index(drop=True)
    removed_intra_dupes = before_intra - len(df)

    # 3. Check and remove cross-split exact duplicates (data leakage prevention)
    cross_split_md5s = 0
    removed_cross_dupes = 0
    if not no_splits:
        cross_split_md5s = int(df[df.duplicated("md5", keep=False)]["md5"].nunique())
        if cross_split_md5s and cfg.drop_cross_split_dupes:
            before_cross = len(df)
            priority = {"train": 0, "val": 1, "test": 2}
            df = (
                df.assign(_prio=df["split"].map(priority))
                .sort_values(["_prio", "path"])
                .drop_duplicates("md5")
                .drop(columns="_prio")
                .reset_index(drop=True)
            )
            removed_cross_dupes = before_cross - len(df)
            logger.warning(
                "Removed %d exact cross-split duplicate rows (kept train > val > test priority).",
                removed_cross_dupes,
            )

    # 4. Carve missing val/test partitions deterministically
    carved_splits: list[str] = []
    if "test" not in set(df["split"]):
        _carve_stratified(df, "train", "test", cfg.test_frac, cfg.seed)
        carved_splits.append("test")
    if "val" not in set(df["split"]):
        val_ratio = cfg.val_frac / (1.0 - cfg.test_frac) if no_splits else cfg.val_frac
        _carve_stratified(df, "train", "val", val_ratio, cfg.seed)
        carved_splits.append("val")

    # 5. Optional subset caps (primarily for deterministic smoke tests)
    for split_name, limit in (
        ("train", cfg.max_train_samples),
        ("val", cfg.max_val_samples),
        ("test", cfg.max_test_samples),
    ):
        if limit is not None:
            df = _cap_split_stratified(df, split_name, int(limit), cfg.seed)

    # 6. Class mapping and consistency check
    classes = sorted(df["label"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["y"] = df["label"].map(class_to_idx).astype(int)
    df = df.sort_values(["split", "label", "path"]).reset_index(drop=True)

    labels_per_split = {s: sorted(g["label"].unique().tolist()) for s, g in df.groupby("split")}
    split_class_mismatch = len({tuple(v) for v in labels_per_split.values()}) > 1
    if split_class_mismatch:
        logger.warning("Class sets differ across splits: %s", labels_per_split)

    # 7. Near-duplicate perceptual audit (dHash)
    near_dupes: list[dict[str, Any]] = []
    if cfg.check_near_duplicates and len(df) <= 5000:
        near_dupes = find_near_duplicates(df, threshold=cfg.dhash_threshold)

    # Build comprehensive dataset integrity report
    split_counts = {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")}
    class_counts_total = {c: int((df["label"] == c).sum()) for c in classes}
    crosstab = pd.crosstab(df["label"], df["split"]).reindex(
        index=classes,
        columns=["train", "val", "test"],
        fill_value=0,
    )
    train_class_counts = {c: int(crosstab.loc[c, "train"]) for c in classes}
    min_train_cls = min(train_class_counts.values()) if train_class_counts else 0
    max_train_cls = max(train_class_counts.values()) if train_class_counts else 0
    imbalance_ratio = (
        round(max_train_cls / min_train_cls, 4) if min_train_cls > 0 else float("inf")
    )

    report: dict[str, Any] = {
        "dataset_root": str(root_path.resolve()),
        "dataset_source": cfg.dataset_source,
        "classes": classes,
        "num_classes": len(classes),
        "initial_valid_images": int(initial_valid_count),
        "final_indexed_images": int(len(df)),
        "corrupted_images_count": len(corrupted_files),
        "corrupted_images": corrupted_files[:50],
        "skipped_unlabeled_count": len(skipped_unlabeled),
        "ignored_outside_splits_count": ignored_outside_splits,
        "conflicting_label_rows_removed": int(removed_conflicting_rows),
        "intra_split_exact_dupes_removed": int(removed_intra_dupes),
        "cross_split_exact_dupes_detected": int(cross_split_md5s),
        "cross_split_exact_dupes_removed": int(removed_cross_dupes),
        "near_duplicate_pairs_detected": len(near_dupes),
        "cross_split_near_duplicate_pairs": sum(1 for p in near_dupes if p["cross_split"]),
        "near_duplicate_samples": near_dupes[:20],
        "predefined_splits_found": not no_splits,
        "carved_splits": carved_splits,
        "split_class_mismatch": split_class_mismatch,
        "split_counts": split_counts,
        "class_counts_total": class_counts_total,
        "class_counts_by_split": {
            split_name: {c: int(crosstab.loc[c, split_name]) for c in classes}
            for split_name in ("train", "val", "test")
        },
        "train_imbalance_ratio": imbalance_ratio,
        "image_dimensions": {
            "width_min": int(df["width"].min()),
            "width_max": int(df["width"].max()),
            "width_median": float(df["width"].median()),
            "height_min": int(df["height"].min()),
            "height_max": int(df["height"].max()),
            "height_median": float(df["height"].median()),
            "unique_resolutions": [
                {"width": int(w), "height": int(h), "count": int(cnt)}
                for (w, h), cnt in df.groupby(["width", "height"]).size().sort_values(ascending=False).head(10).items()
            ],
        },
        "image_formats": {str(k): int(v) for k, v in df["format"].value_counts().items()},
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        save_cols = [c for c in df.columns if c != "dhash"]
        df[save_cols].to_csv(out_path / "index.csv", index=False)
        write_json(out_path / "dataset_report.json", report)

    return df, classes, report
