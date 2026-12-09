"""Technical Audit of KalanchAI Optical Module, Dataset Quality, and Flower-First AI Bottlenecks.

Outputs structured JSON audit to `outputs/kalanchoe/optical_audit_report.json`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kalanchoe_ai.optical import assess_optical_quality
from kalanchoe_ai.predictor import KalanchoePredictor


def _dhash(img: Image.Image, hash_size: int = 8) -> int:
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _illumination_uniformity(img: Image.Image) -> dict[str, float]:
    """Measure spatial illumination uniformity across a 3x3 luminance grid (0-1, 1=perfectly uniform)."""
    small = img.copy()
    small.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    h, w = lum.shape
    grid_means = []
    for r in range(3):
        for c in range(3):
            patch = lum[r * h // 3 : (r + 1) * h // 3, c * w // 3 : (c + 1) * w // 3]
            if patch.size:
                grid_means.append(float(patch.mean()))
    g_arr = np.array(grid_means, dtype=np.float32)
    mean_v = float(g_arr.mean())
    std_v = float(g_arr.std())
    cv = std_v / max(mean_v, 1e-4)
    uniformity_score = max(0.0, min(1.0, 1.0 - cv * 1.4))
    return {
        "uniformity_score": round(uniformity_score, 3),
        "grid_luminance_cv": round(cv, 3),
        "center_to_edge_ratio": round(float(g_arr[4] / max(np.mean(np.delete(g_arr, 4)), 1e-4)), 3),
    }


def main() -> None:
    pkgs = ["cv2", "scipy", "numpy", "PIL", "torch", "sklearn", "albumentations"]
    installed = {p: bool(importlib.util.find_spec(p)) for p in pkgs}
    print("Installed CV libraries:", installed)

    dataset_dir = ROOT / "data" / "kalanchoe" / "dataset"
    splits_csv = ROOT / "outputs" / "kalanchoe" / "index.csv"
    import pandas as pd

    splits_df = pd.read_csv(splits_csv) if splits_csv.exists() else pd.DataFrame()
    print(f"Splits rows: {len(splits_df)}")

    records = []
    md5_seen: dict[str, str] = {}
    exact_dups = []
    dhashes: list[tuple[str, int]] = []
    class_counts: dict[str, int] = {}
    quality_tiers = {"suitable": 0, "suitable_with_limitations": 0, "insufficient": 0}
    low_quality_items = []
    uniformities = []
    sharpnesses = []
    luminances = []
    noises = []

    for cls_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        class_counts[cls_dir.name] = len(imgs)
        for p in imgs:
            raw = p.read_bytes()
            md5 = hashlib.md5(raw).hexdigest()
            rel = f"{cls_dir.name}/{p.name}"
            if md5 in md5_seen:
                exact_dups.append({"duplicate": rel, "original": md5_seen[md5]})
            else:
                md5_seen[md5] = rel

            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            dh = _dhash(rgb)
            dhashes.append((rel, dh))
            q = assess_optical_quality(rgb)
            u = _illumination_uniformity(rgb)
            quality_tiers[q["status"]] = quality_tiers.get(q["status"], 0) + 1
            uniformities.append(u["uniformity_score"])
            sharpnesses.append(q["metrics"]["sharpness_laplacian_var"])
            luminances.append(q["metrics"]["mean_luminance"])
            noises.append(q["metrics"]["noise_sigma"])
            if q["status"] != "suitable":
                low_quality_items.append({
                    "image": rel,
                    "status": q["status"],
                    "score": q["score_pct"],
                    "issues": [i["code"] for i in q["issues"]],
                })
            records.append({"image": rel, "class": cls_dir.name, "quality": q["status"], "score": q["score_pct"], **u})

    # Near duplicates (Hamming <= 4)
    near_dups = []
    for i in range(len(dhashes)):
        for j in range(i + 1, len(dhashes)):
            dist = _hamming(dhashes[i][1], dhashes[j][1])
            if dist <= 4:
                near_dups.append({"a": dhashes[i][0], "b": dhashes[j][0], "hamming": dist})

    # Audit bottleneck on the 26 held-out test images
    predictor = KalanchoePredictor(
        checkpoint_path=ROOT / "checkpoints" / "kalanchoe" / "best.pt",
        mapping_path=ROOT / "configs" / "kalanchoe_mapping.json",
    )
    test_rows = splits_df[splits_df["split"] == "test"] if not splits_df.empty else pd.DataFrame()
    bottlenecks = []
    ood_false_rejects = 0
    correct_main = 0
    total_test = 0
    for _, row in test_rows.iterrows():
        raw_path = row["path"] if "path" in row else row.get("filepath", "")
        p = Path(str(raw_path))
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            continue
        total_test += 1
        raw_lbl = str(row["labels"] if "labels" in row and pd.notna(row["labels"]) else row.get("label", ""))
        gt_labels = set(raw_lbl.split("|"))
        pred = predictor.predict_path(p)
        cs = pred.get("color_summary", {})
        main_c = (cs.get("main_flower_color") or {}).get("class_id")
        pred_cls = main_c or pred.get("predicted_class_id")
        if pred.get("status") == "unsupported":
            ood_false_rejects += 1
        if pred_cls in gt_labels:
            correct_main += 1
        else:
            bottlenecks.append({
                "filename": p.name,
                "gt_labels": sorted(gt_labels),
                "pred_main": pred_cls,
                "raw_top": pred.get("raw_top_class_id"),
                "status": pred.get("status"),
                "ood_sim": pred.get("ood_cosine_similarity"),
                "ood_thresh": pred.get("ood_threshold"),
                "total_flowers": pred.get("flower_counting", {}).get("total_flowers", 0),
                "reasons": pred.get("uncertainty_reasons", []),
            })

    max_cls = max(class_counts.values()) if class_counts else 1
    non_mixed = {k: v for k, v in class_counts.items() if k != "mixed_colors"}
    imbalance_ratio = round(max(non_mixed.values()) / max(1, min(non_mixed.values())), 2) if non_mixed else 1.0

    report = {
        "installed_libraries": installed,
        "dataset_audit": {
            "total_original_images": len(records),
            "class_counts": class_counts,
            "imbalance_ratio_max_to_min": imbalance_ratio,
            "exact_duplicates": exact_dups,
            "near_duplicates_hamming_le_4": near_dups,
            "optical_quality_tiers": quality_tiers,
            "flagged_low_quality_images": low_quality_items,
            "optical_stats_summary": {
                "median_sharpness": round(float(np.median(sharpnesses)), 1) if sharpnesses else 0.0,
                "median_luminance": round(float(np.median(luminances)), 3) if luminances else 0.0,
                "median_noise_sigma": round(float(np.median(noises)), 2) if noises else 0.0,
                "median_illumination_uniformity": round(float(np.median(uniformities)), 3) if uniformities else 0.0,
            },
        },
        "test_split_bottleneck_audit": {
            "total_test_images": total_test,
            "main_color_top1_matches_gt": correct_main,
            "main_color_accuracy": round(correct_main / max(1, total_test), 4),
            "false_unsupported_rejects": ood_false_rejects,
            "failure_cases": bottlenecks,
        },
    }
    out = ROOT / "outputs" / "kalanchoe" / "optical_audit_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved audit to {out}")
    print("Dataset counts:", class_counts, "| Imbalance ratio:", imbalance_ratio)
    print("Exact dups:", len(exact_dups), "| Near dups:", len(near_dups))
    print("Quality tiers:", quality_tiers)
    print(f"Test split ({total_test} imgs): main-color match={correct_main}/{total_test} ({correct_main/max(1,total_test)*100:.1f}%), false unsupported={ood_false_rejects}")
    for b in bottlenecks:
        print("  FAIL:", b)


if __name__ == "__main__":
    main()
