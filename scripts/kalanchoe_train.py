"""CLI to train, calibrate OOD guard, evaluate, and export the Kalanchoe AI prototype."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.config import ExperimentConfig
from bean_disease.data import BeanDataset, build_eval_transform
from bean_disease.models import build_model, load_checkpoint, save_checkpoint
from bean_disease.utils import setup_logging, write_json
from kalanchoe_ai.ood import fit_ood_statistics
from kalanchoe_ai.predictor import KalanchoePredictor
from kalanchoe_ai.trainer import _collect_embeddings_and_probs, train_and_evaluate_kalanchoe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the Kalanchoe AI CNN prototype.")
    parser.add_argument("--config", type=str, default="configs/kalanchoe.yaml", help="Path to Kalanchoe YAML config.")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epoch count.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights.")
    parser.add_argument(
        "--recalibrate-ood",
        action="store_true",
        help="Recalibrate OOD cosine centroids/threshold on existing checkpoints/kalanchoe/best.pt and verify predictions.",
    )
    return parser.parse_args()


def _run_recalibrate_ood() -> None:
    import numpy as np
    import pandas as pd
    from PIL import Image
    import torch
    from torch.utils.data import DataLoader

    ckpt_path = Path("checkpoints/kalanchoe/best.pt")
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    classes = list(ckpt["classes"])
    model = build_model(cfg.arch, len(classes), pretrained=False, dropout=cfg.dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    df = pd.read_csv("outputs/kalanchoe/index.csv")
    eval_tf = build_eval_transform(cfg)
    tr_loader = DataLoader(BeanDataset(df[df["split"] == "train"].reset_index(drop=True), eval_tf), batch_size=16)
    va_loader = DataLoader(BeanDataset(df[df["split"] == "val"].reset_index(drop=True), eval_tf), batch_size=16)
    tr_emb, tr_y, _ = _collect_embeddings_and_probs(model, tr_loader, cfg.arch, torch.device("cpu"))
    va_emb, _, _ = _collect_embeddings_and_probs(model, va_loader, cfg.arch, torch.device("cpu"))
    ood_stats = fit_ood_statistics(tr_emb, tr_y, classes, val_embeddings=va_emb)
    ckpt["ood_stats"] = ood_stats
    save_checkpoint(ckpt_path, ckpt)

    rep_path = Path("outputs/kalanchoe/evaluation_report.json")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    summary_ood = {k: v for k, v in ood_stats.items() if k not in {"centroids", "global_centroid"}}
    rep["ood_stats_summary"] = summary_ood
    write_json(rep_path, rep)
    print("Recalibrated OOD stats:", json.dumps(summary_ood, indent=2))

    predictor = KalanchoePredictor(ckpt_path, "configs/kalanchoe_mapping.json", device="cpu")
    for cls in ("pink_magenta", "yellow", "orange", "red"):
        sub = df[(df["split"] == "test") & (df["label"] == cls)]
        if not sub.empty:
            r = predictor.predict_path(sub.iloc[0]["path"])
            print(
                f"TEST [{cls:12s}] -> color={r['predicted_flower_color']} | "
                f"bean={r['display_label']} | conf={r['confidence_pct']}% | "
                f"sim={r['ood_cosine_similarity']} | status={r['status']}"
            )
    blank = Image.fromarray(np.full((224, 224, 3), 235, dtype=np.uint8))
    rb = predictor.predict_pil(blank, "blank.png")
    print(
        f"UNSUPPORTED [blank] -> color={rb['predicted_flower_color']} | "
        f"bean={rb['display_label']} | status={rb['status']}"
    )


def main() -> None:
    args = parse_args()
    setup_logging("outputs/kalanchoe/train.log")
    if args.recalibrate_ood:
        _run_recalibrate_ood()
        return
    report = train_and_evaluate_kalanchoe(
        config_path=args.config,
        device_override=args.device,
        epochs_override=args.epochs,
        no_pretrained=args.no_pretrained,
    )
    print(
        json.dumps(
            {
                "version": report.get("version"),
                "task_type": report.get("task_type"),
                "arch": report["arch"],
                "classes": report["classes"],
                "class_thresholds": report.get("class_thresholds"),
                "split_totals": report["split_report"]["split_totals"],
                "total_per_class": report["split_report"]["total_per_class"],
                "multilabel_by_split": report["split_report"].get("multilabel_by_split"),
                "best_epoch": report["best_epoch"],
                "ood_stats_summary": report["ood_stats_summary"],
                "evaluation": {
                    k: {
                        m: round(v[m], 4) if isinstance(v[m], float) else v[m]
                        for m in ("num_samples", "macro_f1", "micro_f1", "mAP", "exact_match_ratio", "hamming_accuracy")
                        if m in v
                    }
                    for k, v in report["evaluation"].items()
                },
                "comparison_vs_previous": report.get("comparison_vs_previous"),
                "limitations": report["limitations"],
                "best_checkpoint": report["best_checkpoint"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
