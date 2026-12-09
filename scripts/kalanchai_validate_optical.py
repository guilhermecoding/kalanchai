"""Validate KalanchAI Optical Module color preservation & AI consistency on REAL Kalanchoe photos.

Tests real curated images from all 5 color classes (white, pink_magenta, yellow, red, orange)
plus mixed_colors BEFORE vs. AFTER optical preprocessing, verifying:
1. CIELAB color fidelity passes on real photographs (`delta_ab <= limit`).
2. Optical preprocessing does NOT flip the Flower-First AI main flower color prediction.
3. Objective optical quality metrics behave consistently across varied scenes.

Saves JSON report to `outputs/kalanchoe/optical_validation_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kalanchoe_ai.optical import (
    OpticalPreprocessConfig,
    assess_optical_quality,
    preprocess_optical_image,
)
from kalanchoe_ai.predictor import KalanchoePredictor


def main() -> None:
    dataset_dir = ROOT / "data" / "kalanchoe" / "dataset"
    predictor = KalanchoePredictor(
        checkpoint_path=ROOT / "checkpoints" / "kalanchoe" / "best.pt",
        mapping_path=ROOT / "configs" / "kalanchoe_mapping.json",
    )
    assert predictor.model_loaded, "Trained KalanchAI checkpoint must exist before validation."

    cfg = OpticalPreprocessConfig()
    categories = ["white", "pink_magenta", "yellow", "orange", "red", "mixed_colors"]
    samples_per_cat = 3

    results: list[dict] = []
    preserved_ok = 0
    color_consistent = 0
    total = 0

    for cat in categories:
        cls_dir = dataset_dir / cat
        if not cls_dir.is_dir():
            continue
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )[:samples_per_cat]

        for img_path in files:
            total += 1
            with Image.open(img_path) as im:
                orig_rgb = ImageOps.exif_transpose(im).convert("RGB")

            prep = preprocess_optical_image(orig_rgb, cfg)
            qual = assess_optical_quality(prep.processed_image)

            pred_orig = predictor.predict_pil(orig_rgb, filename=img_path.name)
            pred_proc = predictor.predict_pil(prep.processed_image, filename=img_path.name)

            orig_main = (pred_orig.get("color_summary", {}).get("main_flower_color") or {}).get("class_id") or pred_orig.get("predicted_class_id")
            proc_main = (pred_proc.get("color_summary", {}).get("main_flower_color") or {}).get("class_id") or pred_proc.get("predicted_class_id")

            is_preserved = bool(prep.color_fidelity["color_preserved"])
            is_consistent = orig_main == proc_main
            if is_preserved:
                preserved_ok += 1
            if is_consistent:
                color_consistent += 1

            results.append(
                {
                    "category": cat,
                    "filename": img_path.name,
                    "original_dims": list(prep.original_dimensions),
                    "processed_dims": list(prep.processed_dimensions),
                    "delta_ab": prep.color_fidelity["delta_ab"],
                    "color_preserved": is_preserved,
                    "quality_status": qual["status"],
                    "quality_score": qual["score_pct"],
                    "pred_before_main": orig_main,
                    "pred_after_main": proc_main,
                    "prediction_consistent": is_consistent,
                }
            )
            print(
                f"[{cat:12s}] {img_path.name:36s} | Δab={prep.color_fidelity['delta_ab']:4.2f} "
                f"| Q={qual['status']:25s} ({qual['score_pct']:3d}) | AI: {str(orig_main):12s} -> {str(proc_main):12s} "
                f"({'OK' if is_consistent else 'DIFF'})"
            )

    report = {
        "platform": "KalanchAI",
        "total_real_photos_tested": total,
        "cielab_color_preserved_count": preserved_ok,
        "cielab_color_preserved_rate": round(preserved_ok / max(1, total), 4),
        "ai_main_color_consistent_count": color_consistent,
        "ai_main_color_consistent_rate": round(color_consistent / max(1, total), 4),
        "samples": results,
    }
    out_path = ROOT / "outputs" / "kalanchoe" / "optical_validation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved validation report to {out_path}")
    print(
        f"Summary: {preserved_ok}/{total} CIELAB color-preserved ({report['cielab_color_preserved_rate']*100:.1f}%), "
        f"{color_consistent}/{total} AI main-color consistent ({report['ai_main_color_consistent_rate']*100:.1f}%)."
    )


if __name__ == "__main__":
    main()
