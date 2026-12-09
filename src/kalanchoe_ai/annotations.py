"""YOLO & COCO bounding-box annotation pipeline for individual Kalanchoe flower detection."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import yaml

from bean_disease.utils import write_json
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER

YOLO_CLASS_TO_ID = {cls_name: idx for idx, cls_name in enumerate(CANONICAL_COLOR_ORDER)}


def ensure_yolo_dataset_structure(yolo_root: str | Path = "data/kalanchoe/yolo_dataset") -> Path:
    """Create standard YOLOv8/v11 directory structure and `data.yaml`."""
    root = Path(yolo_root)
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    data_yaml = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(CANONICAL_COLOR_ORDER)},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return root


def save_yolo_annotation(
    image_path: str | Path,
    boxes: list[dict[str, Any]],
    split: str = "train",
    yolo_root: str | Path = "data/kalanchoe/yolo_dataset",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a verified image + per-flower bounding boxes in standard YOLO `.txt` format.

    Each item in `boxes` must have: `{"class_id": str, "bbox": [x0, y0, x1, y1]}` (pixel coords).
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split {split!r}; expected train, val, or test.")

    root = ensure_yolo_dataset_structure(yolo_root)
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"Image not found: {src}")

    with Image.open(src) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        w, h = rgb.size

    stem = f"{src.stem}_{int(time.time() * 1000) % 100000}"
    img_dest = root / "images" / split / f"{stem}.jpg"
    lbl_dest = root / "labels" / split / f"{stem}.txt"
    rgb.save(img_dest, format="JPEG", quality=92)

    yolo_lines: list[str] = []
    valid_boxes: list[dict[str, Any]] = []
    for box in boxes:
        cls_name = str(box["class_id"])
        if cls_name not in YOLO_CLASS_TO_ID:
            raise ValueError(f"Unsupported YOLO class_id: {cls_name!r}")
        x0, y0, x1, y1 = [float(v) for v in box["bbox"]]
        x0, x1 = max(0.0, min(x0, w)), max(0.0, min(x1, w))
        y0, y1 = max(0.0, min(y0, h)), max(0.0, min(y1, h))
        bw, bh = x1 - x0, y1 - y0
        if bw < 4 or bh < 4:
            continue
        cx = (x0 + x1) / (2.0 * w)
        cy = (y0 + y1) / (2.0 * h)
        nw = bw / w
        nh = bh / h
        cls_idx = YOLO_CLASS_TO_ID[cls_name]
        yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        valid_boxes.append({"class_id": cls_name, "bbox": [x0, y0, x1, y1]})

    lbl_dest.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    # Record annotation manifest & provenance
    manifest_path = root / "annotations_manifest.json"
    manifest: list[dict[str, Any]] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    )
    entry = {
        "image_id": stem,
        "split": split,
        "image_path": str(img_dest),
        "label_path": str(lbl_dest),
        "width": w,
        "height": h,
        "num_boxes": len(valid_boxes),
        "boxes": valid_boxes,
        "provenance": provenance or {},
        "annotated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest.append(entry)
    write_json(manifest_path, manifest)
    export_coco_json(root)
    return entry


def export_coco_json(yolo_root: str | Path = "data/kalanchoe/yolo_dataset") -> Path:
    """Export all saved YOLO annotations into standard COCO JSON format."""
    root = Path(yolo_root)
    manifest_path = root / "annotations_manifest.json"
    manifest: list[dict[str, Any]] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    )

    coco: dict[str, Any] = {
        "info": {"description": "GEPIT KalanchAI Individual Flower Annotations", "version": "2.0"},
        "categories": [{"id": idx + 1, "name": name} for idx, name in enumerate(CANONICAL_COLOR_ORDER)],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img_idx, item in enumerate(manifest, start=1):
        coco["images"].append(
            {
                "id": img_idx,
                "file_name": Path(item["image_path"]).name,
                "split": item["split"],
                "width": item["width"],
                "height": item["height"],
            }
        )
        for b in item["boxes"]:
            x0, y0, x1, y1 = b["bbox"]
            bw, bh = x1 - x0, y1 - y0
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": YOLO_CLASS_TO_ID[b["class_id"]] + 1,
                    "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return write_json(root / "annotations_coco.json", coco)


def summarize_yolo_annotations(yolo_root: str | Path = "data/kalanchoe/yolo_dataset") -> dict[str, Any]:
    """Report current annotated image & bounding-box counts and readiness for supervised YOLO training."""
    root = ensure_yolo_dataset_structure(yolo_root)
    manifest_path = root / "annotations_manifest.json"
    manifest: list[dict[str, Any]] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    )
    by_split = {"train": 0, "val": 0, "test": 0}
    by_class = {c: 0 for c in CANONICAL_COLOR_ORDER}
    total_boxes = 0
    for item in manifest:
        sp = item.get("split", "train")
        if sp in by_split:
            by_split[sp] += 1
        for b in item.get("boxes", []):
            cid = b.get("class_id")
            if cid in by_class:
                by_class[cid] += 1
            total_boxes += 1

    min_recommended_images = 50
    return {
        "yolo_root": str(root.resolve()),
        "data_yaml": str((root / "data.yaml").resolve()),
        "annotated_images_total": len(manifest),
        "annotated_images_by_split": by_split,
        "annotated_boxes_total": total_boxes,
        "annotated_boxes_by_class": by_class,
        "ready_for_supervised_yolo_training": len(manifest) >= min_recommended_images and by_split["val"] >= 10,
        "recommended_minimum_annotated_images": min_recommended_images,
    }
