"""Safe multi-label dataset expansion and staging queue for future Kalanchoe photographs."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from bean_disease.data.inspection import IMAGE_EXTENSIONS, compute_dhash, compute_md5
from bean_disease.utils import write_json
from kalanchoe_ai.mapping import KalanchoeMapping


def _load_manifest(staging_dir: Path) -> list[dict[str, Any]]:
    manifest_path = staging_dir / "staging_manifest.json"
    if not manifest_path.exists():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _save_manifest(staging_dir: Path, items: list[dict[str, Any]]) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    return write_json(staging_dir / "staging_manifest.json", items)


def _collect_existing_hashes(dataset_dir: Path, staging_dir: Path) -> tuple[set[str], list[tuple[int, str]]]:
    md5s: set[str] = set()
    dhashes: list[tuple[int, str]] = []
    for folder in (dataset_dir, staging_dir):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                md5s.add(compute_md5(path))
                with Image.open(path) as im:
                    dhashes.append((compute_dhash(ImageOps.exif_transpose(im).convert("RGB")), str(path)))
            except Exception:
                continue
    return md5s, dhashes


def _normalize_labels_input(
    proposed_label: str | list[str],
    valid_labels: set[str],
) -> list[str]:
    if isinstance(proposed_label, str):
        raw = [t.strip() for t in proposed_label.replace(",", "|").split("|") if t.strip()]
    else:
        raw = [str(t).strip() for t in proposed_label if str(t).strip()]
    unique = sorted(set(raw))
    if not unique:
        raise ValueError("At least one flower color label must be specified.")
    invalid = [c for c in unique if c not in valid_labels]
    if invalid:
        raise ValueError(f"Unsupported label(s) {invalid}. Choose from {sorted(valid_labels)}.")
    return unique


def stage_new_image(
    image_bytes: bytes,
    original_filename: str,
    proposed_label: str | list[str],
    mapping: KalanchoeMapping,
    staging_dir: str | Path = "data/kalanchoe/staging",
    dataset_dir: str | Path = "data/kalanchoe/dataset",
    author: str = "",
    source_note: str = "",
    license_name: str = "User-contributed (GEPIT)",
) -> dict[str, Any]:
    """Validate, deduplicate, and place a new single- or multi-label photograph into the review queue."""
    valid_labels = set(mapping.supported_class_ids())
    labels_list = _normalize_labels_input(proposed_label, valid_labels)

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Uploaded file is not a valid readable image: {exc}") from exc

    width, height = img.size
    min_dim = int(mapping.thresholds.get("min_image_dim", 64))
    if width < min_dim or height < min_dim:
        raise ValueError(f"Image is too small ({width}x{height}px). Minimum required dimension is {min_dim}px.")

    stage_root = Path(staging_dir)
    data_root = Path(dataset_dir)
    stage_root.mkdir(parents=True, exist_ok=True)

    timestamp = int(time.time() * 1000)
    short_hash = hashlib.md5(image_bytes).hexdigest()[:8]
    item_id = f"staged_{timestamp}_{short_hash}"
    dest_path = stage_root / f"{item_id}.jpg"

    if max(width, height) > 1200:
        img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        width, height = img.size
    img.save(dest_path, format="JPEG", quality=92)

    new_md5 = compute_md5(dest_path)
    new_dhash = compute_dhash(img)

    _, existing_dhashes = _collect_existing_hashes(data_root, stage_root)
    near_dup_match: str | None = None
    for dh, p_str in existing_dhashes:
        if Path(p_str).resolve() == dest_path.resolve():
            continue
        if (new_dhash ^ dh).bit_count() <= 4:
            near_dup_match = p_str
            break

    exact_dup = False
    for folder in (data_root, stage_root):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if path.resolve() == dest_path.resolve():
                continue
            if compute_md5(path) == new_md5:
                exact_dup = True
                break

    if exact_dup:
        dest_path.unlink(missing_ok=True)
        raise ValueError("Duplicate image detected (exact MD5 match already exists in dataset or staging).")

    primary = "mixed_colors" if len(labels_list) >= 2 else labels_list[0]
    record = {
        "item_id": item_id,
        "original_filename": original_filename,
        "staged_path": str(dest_path),
        "proposed_label": primary,
        "proposed_labels": labels_list,
        "author": author.strip() or "GEPIT Contributor",
        "source_note": source_note.strip() or "Manual UI/CLI submission",
        "license": license_name.strip() or "User-contributed (GEPIT)",
        "width": int(width),
        "height": int(height),
        "md5": new_md5,
        "dhash": str(new_dhash),
        "near_duplicate_warning": near_dup_match,
        "review_status": "pending_review",
        "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    manifest = _load_manifest(stage_root)
    manifest.append(record)
    _save_manifest(stage_root, manifest)
    return record


def list_staged_items(staging_dir: str | Path = "data/kalanchoe/staging") -> list[dict[str, Any]]:
    return _load_manifest(Path(staging_dir))


def approve_staged_item(
    item_id: str,
    verified_label: str | list[str] | None = None,
    reviewer_note: str = "",
    staging_dir: str | Path = "data/kalanchoe/staging",
    dataset_dir: str | Path = "data/kalanchoe/dataset",
    metadata_csv: str | Path = "data/kalanchoe/metadata.csv",
    mapping: KalanchoeMapping | None = None,
) -> dict[str, Any]:
    """Promote a reviewed single- or multi-label staged image into the verified training dataset."""
    stage_root = Path(staging_dir)
    data_root = Path(dataset_dir)
    meta_path = Path(metadata_csv)
    manifest = _load_manifest(stage_root)

    target_item = next((m for m in manifest if m["item_id"] == item_id), None)
    if target_item is None:
        raise FileNotFoundError(f"Staged item not found: {item_id}")
    if target_item["review_status"] != "pending_review":
        raise ValueError(f"Item {item_id} is already '{target_item['review_status']}'.")

    raw_lbl = verified_label or target_item.get("proposed_labels") or target_item["proposed_label"]
    valid_set = set(mapping.supported_class_ids()) if mapping is not None else {
        "pink_magenta", "yellow", "orange", "red", "white"
    }
    final_labels = _normalize_labels_input(raw_lbl, valid_set)
    folder_label = "mixed_colors" if len(final_labels) >= 2 else final_labels[0]

    src_path = Path(target_item["staged_path"])
    if not src_path.exists():
        raise FileNotFoundError(f"Staged image file missing on disk: {src_path}")

    dest_dir = data_root / folder_label
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{item_id}.jpg"
    src_path.replace(dest_path)

    target_item["review_status"] = "approved"
    target_item["verified_label"] = folder_label
    target_item["verified_labels"] = final_labels
    target_item["dataset_path"] = str(dest_path)
    target_item["reviewer_note"] = reviewer_note
    target_item["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_manifest(stage_root, manifest)

    new_row = {
        "id": item_id,
        "origin": "user_ingested",
        "title": target_item["original_filename"],
        "label": folder_label,
        "labels": "|".join(final_labels),
        "path": str(dest_path),
        "page_url": target_item["source_note"],
        "download_url": "",
        "author": target_item["author"],
        "license": target_item["license"],
        "width": target_item["width"],
        "height": target_item["height"],
        "md5": target_item["md5"],
        "dhash": target_item["dhash"],
        "group_id": f"ingested_{item_id}",
        "verification_note": f"human_reviewed:{reviewer_note or 'approved'}",
        "status": "verified",
    }
    if meta_path.exists():
        df = pd.read_csv(meta_path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([new_row])
    df.to_csv(meta_path, index=False)
    return target_item


def reject_staged_item(
    item_id: str,
    reason: str = "",
    staging_dir: str | Path = "data/kalanchoe/staging",
) -> dict[str, Any]:
    stage_root = Path(staging_dir)
    manifest = _load_manifest(stage_root)
    target_item = next((m for m in manifest if m["item_id"] == item_id), None)
    if target_item is None:
        raise FileNotFoundError(f"Staged item not found: {item_id}")

    Path(target_item["staged_path"]).unlink(missing_ok=True)
    target_item["review_status"] = "rejected"
    target_item["reviewer_note"] = reason or "Rejected during review"
    target_item["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_manifest(stage_root, manifest)
    return target_item
