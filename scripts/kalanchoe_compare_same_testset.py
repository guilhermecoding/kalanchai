"""Controlled apples-to-apples comparison of v4 vs v5 on the EXACT SAME locked independent test set."""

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
import torch
from torch.utils.data import DataLoader

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_eval_transform
from bean_disease.models import load_checkpoint
from bean_disease.utils import write_json
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.dataset import IsolatedFlowerDataset
from kalanchoe_ai.trainer import _collect_embeddings_and_probs, _evaluate_multilabel_split


def _eval_ckpt_on_df(ckpt_path: Path, test_df: pd.DataFrame) -> dict[str, Any]:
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
    return _evaluate_multilabel_split(y_true, probs, classes, thresholds)


def main() -> None:
    v4_idx = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "v4_flower_first" / "index.csv")
    shared_test_df = v4_idx[v4_idx["split"] == "test"].copy()
    print(f"Evaluating v4 and v5 on the EXACT SAME {len(shared_test_df)}-image independent test set...")

    v4_eval = _eval_ckpt_on_df(ROOT / "checkpoints" / "kalanchoe" / "v4_flower_first" / "best.pt", shared_test_df)
    v5_eval = _eval_ckpt_on_df(ROOT / "checkpoints" / "kalanchoe" / "best.pt", shared_test_df)

    comparison = {
        "shared_test_set_size": int(len(shared_test_df)),
        "v4_flower_first": v4_eval,
        "v5_expanded_flower_first": v5_eval,
        "deltas_v5_minus_v4": {
            "macro_f1": round(v5_eval["macro_f1"] - v4_eval["macro_f1"], 4),
            "micro_f1": round(v5_eval["micro_f1"] - v4_eval["micro_f1"], 4),
            "mAP": round(v5_eval["mAP"] - v4_eval["mAP"], 4),
            "hamming_accuracy": round(v5_eval["hamming_accuracy"] - v4_eval["hamming_accuracy"], 4),
            "exact_match_ratio": round(v5_eval["exact_match_ratio"] - v4_eval["exact_match_ratio"], 4),
            "white_f1": round(
                v5_eval["per_class"]["white"]["f1_score"] - v4_eval["per_class"]["white"]["f1_score"], 4
            ),
            "pink_f1": round(
                v5_eval["per_class"]["pink_magenta"]["f1_score"] - v4_eval["per_class"]["pink_magenta"]["f1_score"], 4
            ),
            "yellow_f1": round(
                v5_eval["per_class"]["yellow"]["f1_score"] - v4_eval["per_class"]["yellow"]["f1_score"], 4
            ),
            "orange_f1": round(
                v5_eval["per_class"]["orange"]["f1_score"] - v4_eval["per_class"]["orange"]["f1_score"], 4
            ),
            "red_f1": round(
                v5_eval["per_class"]["red"]["f1_score"] - v4_eval["per_class"]["red"]["f1_score"], 4
            ),
        },
    }
    out = write_json(ROOT / "outputs" / "kalanchoe" / "v4_vs_v5_same_testset_comparison.json", comparison)
    print(json.dumps(comparison["deltas_v5_minus_v4"], indent=2))
    print(f"Saved full comparison to {out}")


if __name__ == "__main__":
    main()
