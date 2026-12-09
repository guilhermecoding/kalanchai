"""Forensic Stage-1 diagnostic script auditing pink/magenta and white Kalanchoe classification errors."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from PIL import Image

from bean_disease.utils import write_json
from kalanchoe_ai.predictor import KalanchoePredictor
from kalanchoe_ai.segmentation import segment_flower_roi


def rgb_to_cielab_stats(pil_img: Image.Image) -> dict[str, float]:
    """Compute robust median CIELAB (L*, a*, b*, Chroma C*) on non-masked floral foreground pixels."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    neutral = np.array([124.0, 116.0, 104.0], dtype=np.float32) / 255.0
    dist = np.linalg.norm(arr - neutral[None, None, :], axis=-1)
    fg = arr[dist > 0.08]
    if len(fg) < 20:
        fg = arr.reshape(-1, 3)

    lin = np.where(fg <= 0.04045, fg / 12.92, ((fg + 0.055) / 1.055) ** 2.4)
    x = (lin[:, 0] * 0.4124564 + lin[:, 1] * 0.3575761 + lin[:, 2] * 0.1804375) / 0.95047
    y = (lin[:, 0] * 0.2126729 + lin[:, 1] * 0.7151522 + lin[:, 2] * 0.0721750) / 1.00000
    z = (lin[:, 0] * 0.0193339 + lin[:, 1] * 0.1191920 + lin[:, 2] * 0.9503041) / 1.08883

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    chroma = np.hypot(a_star, b_star)
    return {
        "L": round(float(np.median(l_star)), 1),
        "a": round(float(np.median(a_star)), 1),
        "b": round(float(np.median(b_star)), 1),
        "C": round(float(np.median(chroma)), 1),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "index.csv")
    predictor = KalanchoePredictor(
        ROOT / "checkpoints" / "kalanchoe" / "best.pt",
        ROOT / "configs" / "kalanchoe_mapping.json",
        device="cpu",
    )

    report: dict[str, Any] = {"classes_audited": {}, "root_cause_findings": []}

    for target_cls in ("white", "pink_magenta"):
        sub = df[df["labels"].str.contains(target_cls)].copy()
        rows_out: list[dict[str, Any]] = []
        seg_modes: dict[str, int] = {}
        missed_val_test: list[dict[str, Any]] = []

        print(f"\n=== AUDIT: {target_cls} (total={len(sub)}) ===")
        for row in sub.itertuples(index=False):
            path = Path(str(row.path))
            with Image.open(path) as im:
                seg = segment_flower_roi(im)
                lab = rgb_to_cielab_stats(seg.isolated_image if seg.flower_detected else im)
                res = predictor.predict_pil(im, path.name)

            seg_modes[seg.mode] = seg_modes.get(seg.mode, 0) + 1
            probs = {p["class_id"]: p["percentage"] for p in res["probabilities"]}
            det = [c["class_id"] for c in res["detected_categories"]]
            hit = target_cls in det

            rec = {
                "file": path.name,
                "split": row.split,
                "true_labels": row.labels,
                "seg_mode": seg.mode,
                "seg_detected": seg.flower_detected,
                "flower_area": round(seg.flower_area_ratio, 3),
                "lab": lab,
                "probs": probs,
                "predicted": det,
                "hit": hit,
                "ood_sim": res["ood_cosine_similarity"],
                "status": res["status"],
            }
            rows_out.append(rec)
            if row.split in {"val", "test"} and not hit:
                missed_val_test.append(rec)

            print(
                f"[{row.split:5s}] {path.name:22s} | true={row.labels:18s} | "
                f"seg={seg.mode:16s} area={seg.flower_area_ratio:.2f} | "
                f"LAB=({lab['L']:4.1f},{lab['a']:5.1f},{lab['b']:5.1f}) C={lab['C']:4.1f} | "
                f"p_pink={probs['pink_magenta']:5.1f}% p_white={probs['white']:5.1f}% "
                f"p_red={probs['red']:5.1f}% p_yel={probs['yellow']:5.1f}% | det={det}"
            )

        report["classes_audited"][target_cls] = {
            "total": len(rows_out),
            "seg_modes": seg_modes,
            "missed_val_test_count": len(missed_val_test),
            "missed_val_test": missed_val_test,
            "samples": rows_out,
        }

    out_path = write_json(ROOT / "outputs" / "kalanchoe" / "color_diagnostic_report.json", report)
    print(f"\nSaved full diagnostic report to {out_path}")


if __name__ == "__main__":
    main()
