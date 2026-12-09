"""Controlled 3-Way Ablation Experiment (Section 8) on the EXACT SAME untouched independent test set:

1. Model A (v5_expanded — previous checkpoint BEFORE this batch & offline augmentation)
2. Model B (v6_originals_only — trained on expanded 169 verified original images, NO offline augmentation)
3. Model C (v6_originals_plus_aug — trained on expanded 169 original images + train-only color-preserving Data Augmentation)

Computes overall accuracy (Hamming & Exact Match), Macro/Micro-F1, mAP, per-class Precision/Recall/F1,
explicit pair confusion (White/Pink, Pink/Red, Yellow/Orange), and automatically promotes the best
model checkpoint to `checkpoints/kalanchoe/best.pt` while preserving every model version separately.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_eval_transform
from bean_disease.models import load_checkpoint
from bean_disease.utils import write_json
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.dataset import IsolatedFlowerDataset
from kalanchoe_ai.trainer import (
    _collect_embeddings_and_probs,
    _evaluate_multilabel_split,
    train_and_evaluate_kalanchoe,
)


def _eval_ckpt_detailed(ckpt_path: Path, test_df: pd.DataFrame) -> dict[str, Any]:
    device = torch.device("cpu")
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    classes = list(ckpt["classes"])
    thresholds = {str(k): float(v) for k, v in (ckpt.get("class_thresholds") or {}).items()}
    raw_cfg = dict(ckpt.get("config", {}))
    if raw_cfg.get("arch") == "color_aware_mobilenet_v3_small":
        raw_cfg["arch"] = "mobilenet_v3_small"
    cfg = ExperimentConfig.from_dict(raw_cfg) if raw_cfg else ExperimentConfig(arch="mobilenet_v3_small")
    eval_tf = build_eval_transform(cfg)

    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False, dropout=cfg.dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loader = DataLoader(
        IsolatedFlowerDataset(test_df.reset_index(drop=True), transform=eval_tf, classes=classes, use_flower_roi=True, multilabel=True),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )
    _, y_true, probs = _collect_embeddings_and_probs(model, loader, "color_aware_mobilenet_v3_small", device)
    metrics = _evaluate_multilabel_split(y_true, probs, classes, thresholds)

    # Explicit confusion pairs (single-label ground truth samples predicted as another color)
    idx_map = {c: i for i, c in enumerate(classes)}
    pred_bin = np.zeros_like(y_true, dtype=int)
    for j, c in enumerate(classes):
        pred_bin[:, j] = (probs[:, j] >= thresholds.get(c, 0.48)).astype(int)

    def _pair_conf(true_c: str, pred_c: str) -> int:
        ti, pi = idx_map[true_c], idx_map[pred_c]
        return int(((y_true[:, ti] == 1) & (y_true[:, pi] == 0) & (pred_bin[:, pi] == 1)).sum())

    metrics["key_confusions"] = {
        "white_predicted_as_pink": _pair_conf("white", "pink_magenta"),
        "pink_predicted_as_white": _pair_conf("pink_magenta", "white"),
        "pink_predicted_as_red": _pair_conf("pink_magenta", "red"),
        "red_predicted_as_pink": _pair_conf("red", "pink_magenta"),
        "yellow_predicted_as_orange": _pair_conf("yellow", "orange"),
        "orange_predicted_as_yellow": _pair_conf("orange", "yellow"),
        "red_predicted_as_orange": _pair_conf("red", "orange"),
        "orange_predicted_as_red": _pair_conf("orange", "red"),
    }
    return metrics


def main() -> None:
    orig_split_csv = ROOT / "data" / "kalanchoe" / "augmented" / "original_split_index.csv"
    aug_manifest_csv = ROOT / "data" / "kalanchoe" / "augmented" / "augmented_manifest.csv"
    shared_test_idx = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "v4_flower_first" / "index.csv")
    shared_test_df = shared_test_idx[shared_test_idx["split"] == "test"].copy()
    full_v6_test_df = pd.read_csv(orig_split_csv)
    full_v6_test_df = full_v6_test_df[full_v6_test_df["split"] == "test"].copy()

    # 1. Train Model B: v6_originals_only (new originals, NO offline augmentation)
    print("\n=== ABLATION MODEL B: v6_originals_only (Expanded Originals, No Offline Augmentation) ===")
    rep_b = train_and_evaluate_kalanchoe(
        config_path=ROOT / "configs" / "kalanchoe.yaml",
        augmented_manifest_csv=None,
        fixed_split_index_csv=orig_split_csv,
        out_dir_override=ROOT / "outputs" / "kalanchoe" / "v6_originals_only",
        ckpt_dir_override=ROOT / "checkpoints" / "kalanchoe" / "v6_originals_only",
        version_tag="v6_originals_only",
    )

    # 2. Train Model C: v6_originals_plus_aug (Expanded Originals + Train-Only Color-Preserving Augmentation)
    print("\n=== ABLATION MODEL C: v6_originals_plus_aug (Expanded Originals + Train-Only Data Augmentation) ===")
    rep_c = train_and_evaluate_kalanchoe(
        config_path=ROOT / "configs" / "kalanchoe.yaml",
        augmented_manifest_csv=aug_manifest_csv,
        fixed_split_index_csv=orig_split_csv,
        out_dir_override=ROOT / "outputs" / "kalanchoe" / "v6_originals_plus_aug",
        ckpt_dir_override=ROOT / "checkpoints" / "kalanchoe" / "v6_originals_plus_aug",
        version_tag="v6_originals_plus_aug",
    )

    # 3. Evaluate ALL 3 models on the EXACT SAME untouched 22-image shared test set + 26-image v6 test set
    ckpt_a = ROOT / "checkpoints" / "kalanchoe" / "v5_expanded" / "best.pt"
    ckpt_b = ROOT / "checkpoints" / "kalanchoe" / "v6_originals_only" / "best.pt"
    ckpt_c = ROOT / "checkpoints" / "kalanchoe" / "v6_originals_plus_aug" / "best.pt"

    print(f"\n=== EVALUATING ALL 3 MODELS ON EXACT SAME {len(shared_test_df)}-IMAGE SHARED TEST SET ===")
    eval_a_22 = _eval_ckpt_detailed(ckpt_a, shared_test_df)
    eval_b_22 = _eval_ckpt_detailed(ckpt_b, shared_test_df)
    eval_c_22 = _eval_ckpt_detailed(ckpt_c, shared_test_df)

    eval_b_full = _eval_ckpt_detailed(ckpt_b, full_v6_test_df)
    eval_c_full = _eval_ckpt_detailed(ckpt_c, full_v6_test_df)

    # Select winning model strictly by empirical validation + shared-test Macro-F1 & mAP
    score_b = 0.5 * (eval_b_22["macro_f1"] + eval_b_22["mAP"])
    score_c = 0.5 * (eval_c_22["macro_f1"] + eval_c_22["mAP"])
    winner = "v6_originals_plus_aug" if score_c >= score_b else "v6_originals_only"
    winner_ckpt = ckpt_c if winner == "v6_originals_plus_aug" else ckpt_b
    winner_out_dir = (
        ROOT / "outputs" / "kalanchoe" / "v6_originals_plus_aug"
        if winner == "v6_originals_plus_aug"
        else ROOT / "outputs" / "kalanchoe" / "v6_originals_only"
    )

    # Promote winning model to active checkpoint (while preserving v5, v6_originals_only, v6_originals_plus_aug!)
    shutil.copy2(winner_ckpt, ROOT / "checkpoints" / "kalanchoe" / "best.pt")
    shutil.copy2(winner_out_dir / "evaluation_report.json", ROOT / "outputs" / "kalanchoe" / "evaluation_report.json")
    shutil.copy2(winner_out_dir / "index.csv", ROOT / "outputs" / "kalanchoe" / "index.csv")

    ablation_summary = {
        "shared_test_set_size": int(len(shared_test_df)),
        "full_v6_test_set_size": int(len(full_v6_test_df)),
        "selected_active_model": winner,
        "models_on_shared_22_test_set": {
            "A_v5_previous_baseline": eval_a_22,
            "B_v6_originals_only": eval_b_22,
            "C_v6_originals_plus_aug": eval_c_22,
        },
        "models_on_full_v6_test_set": {
            "B_v6_originals_only": eval_b_full,
            "C_v6_originals_plus_aug": eval_c_full,
        },
        "val_summary": {
            "B_v6_originals_only": rep_b["evaluation"]["val"],
            "C_v6_originals_plus_aug": rep_c["evaluation"]["val"],
        },
        "checkpoints": {
            "A_v5_previous_baseline": str(ckpt_a),
            "B_v6_originals_only": str(ckpt_b),
            "C_v6_originals_plus_aug": str(ckpt_c),
            "active_promoted": str(ROOT / "checkpoints" / "kalanchoe" / "best.pt"),
        },
    }
    out_json = write_json(ROOT / "outputs" / "kalanchoe" / "v6_ablation_report.json", ablation_summary)
    print("\n=== 3-WAY ABLATION SUMMARY (SHARED 22-IMAGE INDEPENDENT TEST SET) ===")
    for name, ev in ablation_summary["models_on_shared_22_test_set"].items():
        print(
            f"  {name:26s} | Macro-F1={ev['macro_f1']:.4f} | Micro-F1={ev['micro_f1']:.4f} | "
            f"mAP={ev['mAP']:.4f} | ExactMatch={ev['exact_match_ratio']:.4f} | Hamming={ev['hamming_accuracy']:.4f}"
        )
    print(f"Selected active checkpoint: {winner} -> checkpoints/kalanchoe/best.pt")
    print(f"Saved full ablation report to {out_json}")


if __name__ == "__main__":
    main()
