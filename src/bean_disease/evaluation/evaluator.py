"""Rigorous model evaluation pipeline with strict validation-before-test discipline."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bean_disease.config import ExperimentConfig
from bean_disease.data import make_dataloaders
from bean_disease.models import build_model, load_checkpoint
from bean_disease.training import plot_training_curves
from bean_disease.utils import write_json

logger = logging.getLogger("bean_disease")

CMAP = LinearSegmentedColormap.from_list(
    "bean_blues",
    ["#ffffff", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"],
)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader, returning ground-truth indices and class probabilities."""
    model.eval()
    all_targets: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        views = [images, images.flip(3), images.flip(2)] if tta else [images]
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp and device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            probs = torch.stack([model(v).float().softmax(dim=1) for v in views]).mean(dim=0)
        all_targets.append(targets.cpu())
        all_probs.append(probs.cpu())

    return torch.cat(all_targets).numpy(), torch.cat(all_probs).numpy()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    title: str,
    out_path: str | Path,
) -> tuple[np.ndarray, Path]:
    """Generate and save a row-normalized confusion matrix figure."""
    k = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    im = ax.imshow(cm_norm, cmap=CMAP, vmin=0.0, vmax=1.0)
    for i in range(k):
        for j in range(k):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n{cm_norm[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if cm_norm[i, j] > 0.5 else "#222222",
            )
    ax.set(
        xticks=range(k),
        yticks=range(k),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row proportion (Recall)")
    fig.tight_layout()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return cm, target


def _save_error_grid(errors_df: pd.DataFrame, out_path: Path, max_items: int = 12) -> Path | None:
    """Save a visual grid of the highest-confidence misclassifications."""
    if errors_df.empty:
        return None
    subset = errors_df.head(max_items)
    paths = subset["path"].tolist()
    titles = [
        f"true: {row.label}\npred: {row.pred} ({row.conf:.0%})"
        for row in subset.itertuples(index=False)
    ]
    ncols = 4
    nrows = max(1, -(-len(paths) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.8, nrows * 2.8), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, path, title in zip(axes.flat, paths, titles):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((256, 256))
            ax.imshow(im)
        ax.set_title(title, fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def _compute_split_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    y_pred = probs.argmax(axis=1)
    labels_idx = list(range(len(classes)))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls_name: {
            "precision": float(report_dict[cls_name]["precision"]),
            "recall": float(report_dict[cls_name]["recall"]),
            "f1_score": float(report_dict[cls_name]["f1-score"]),
            "support": int(report_dict[cls_name]["support"]),
        }
        for cls_name in classes
    }
    return {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_idx).tolist(),
    }


def _diagnose_training_and_eval(
    history_df: pd.DataFrame | None,
    split_metrics: dict[str, Any],
    train_df: pd.DataFrame,
    classes: list[str],
) -> list[str]:
    """Produce data-driven diagnostic observations regarding fit quality and limitations."""
    notes: list[str] = []

    # Class balance check
    counts = [int((train_df["label"] == c).sum()) for c in classes]
    min_c, max_c = min(counts), max(counts)
    if min_c == 0:
        notes.append("CRITICAL: At least one class has zero samples in the training split.")
    elif max_c / min_c > 1.5:
        notes.append(
            f"Class imbalance detected in training split (ratio {max_c / min_c:.2f}:1). "
            "Consider enabling `use_class_weights: true`."
        )
    else:
        notes.append(
            f"Training class distribution is approximately balanced (ratio {max_c / min_c:.2f}:1)."
        )

    # Overfitting / underfitting check from training history
    if history_df is not None and not history_df.empty:
        last_row = history_df.iloc[-1]
        acc_gap = float(last_row["train_acc"] - last_row["val_acc"])
        loss_gap = float(last_row["val_loss"] - last_row["train_loss"])
        if acc_gap > 0.10 or loss_gap > 0.30:
            notes.append(
                f"Potential overfitting observed at epoch {int(last_row['epoch'])}: "
                f"train_acc={last_row['train_acc']:.3f} vs val_acc={last_row['val_acc']:.3f} "
                f"(gap={acc_gap:+.3f}), val_loss-train_loss={loss_gap:+.3f}."
            )
        elif float(last_row["train_acc"]) < 0.70 and float(last_row["val_acc"]) < 0.70:
            notes.append(
                f"Potential underfitting observed: train_acc={last_row['train_acc']:.3f}, "
                f"val_acc={last_row['val_acc']:.3f}. More epochs, unfreezing, or LR tuning may be needed."
            )
        else:
            notes.append(
                f"Train/validation generalization gap appears controlled at epoch {int(last_row['epoch'])} "
                f"(train_acc={last_row['train_acc']:.3f}, val_acc={last_row['val_acc']:.3f})."
            )

    # Weakest class recall check
    primary_split = "test" if "test" in split_metrics else "val"
    per_cls = split_metrics[primary_split]["per_class"]
    weakest_cls = min(per_cls.items(), key=lambda item: item[1]["recall"])
    notes.append(
        f"Lowest recall on '{primary_split}' split is class '{weakest_cls[0]}' "
        f"(recall={weakest_cls[1]['recall']:.4f}, F1={weakest_cls[1]['f1_score']:.4f}, "
        f"support={weakest_cls[1]['support']})."
    )
    notes.append(
        "Scientific scope note: metrics measure closed-set 3-class RGB leaf classification "
        "on the evaluated dataset; pre-symptomatic early disease detection requires stage-labeled "
        "or longitudinal severity data beyond standard iBean annotations."
    )
    return notes


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Evaluation Report — GEPIT Bean Disease Classification",
        "",
        f"- **Architecture:** `{report['arch']}`",
        f"- **Checkpoint:** `{report['checkpoint']}` (epoch `{report['checkpoint_epoch']}`)",
        f"- **TTA Enabled:** `{report['tta_used']}` (selection policy: `{report['tta_policy']}`)",
        f"- **Classes:** `{', '.join(report['classes'])}`",
        "",
        "## Summary Metrics",
        "",
        "| Split | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split_name, metrics in report["splits"].items():
        lines.append(
            f"| `{split_name}` | {metrics['num_samples']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_precision']:.4f} | {metrics['macro_recall']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} |"
        )

    for split_name, metrics in report["splits"].items():
        lines.extend(
            [
                "",
                f"## Per-Class Performance (`{split_name}`)",
                "",
                "| Class | Precision | Recall | F1-Score | Support |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for cls_name, cls_m in metrics["per_class"].items():
            lines.append(
                f"| `{cls_name}` | {cls_m['precision']:.4f} | {cls_m['recall']:.4f} | "
                f"{cls_m['f1_score']:.4f} | {cls_m['support']} |"
            )

    lines.extend(["", "## Diagnostic Findings", ""])
    for note in report["diagnostics"]:
        lines.append(f"- {note}")

    lines.extend(["", "## Generated Artifacts", ""])
    for key, path in report["artifacts"].items():
        if path:
            lines.append(f"- **{key}:** `{path}`")
    lines.append("")
    return "\n".join(lines)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    device: torch.device,
    out_dir: str | Path | None = None,
    evaluate_test: bool = True,
    tta_override: bool | None = None,
    auto_select_tta: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a trained checkpoint strictly on validation first, then optionally on test."""
    eval_dir = Path(out_dir or cfg.out_dir) / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    classes: list[str] = list(ckpt["classes"])
    arch = str(ckpt.get("arch", cfg.arch))
    ckpt_epoch = int(ckpt.get("epoch", -1))

    # Build model without downloading ImageNet weights because trained weights are loaded from checkpoint
    model = build_model(
        arch=arch,
        num_classes=len(classes),
        pretrained=False,
        dropout=cfg.dropout,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loaders = make_dataloaders(df, cfg, device)
    use_amp = bool(cfg.use_amp and device.type == "cuda")

    # Step 1: Validation-only TTA decision (never peek at test for TTA selection)
    use_auto_tta = cfg.auto_select_tta if auto_select_tta is None else bool(auto_select_tta)
    val_tta_comparison: dict[str, Any] = {}
    if tta_override is not None:
        tta_used = bool(tta_override)
        tta_policy = "explicit_cli_override"
        y_val, p_val = predict_loader(model, loaders["val"], device, use_amp=use_amp, tta=tta_used)
    elif use_auto_tta:
        tta_policy = "selected_strictly_on_validation"
        y_val_no, p_val_no = predict_loader(model, loaders["val"], device, use_amp=use_amp, tta=False)
        y_val_yes, p_val_yes = predict_loader(model, loaders["val"], device, use_amp=use_amp, tta=True)
        f1_no = float(f1_score(y_val_no, p_val_no.argmax(1), average="macro", zero_division=0))
        f1_yes = float(f1_score(y_val_yes, p_val_yes.argmax(1), average="macro", zero_division=0))
        val_tta_comparison = {"val_macro_f1_no_tta": f1_no, "val_macro_f1_tta": f1_yes}
        tta_used = f1_yes > f1_no
        y_val, p_val = (y_val_yes, p_val_yes) if tta_used else (y_val_no, p_val_no)
        logger.info(
            "Validation TTA comparison: no_tta=%.4f vs tta=%.4f -> selected tta=%s",
            f1_no,
            f1_yes,
            tta_used,
        )
    else:
        tta_used = bool(cfg.tta)
        tta_policy = "config_default"
        y_val, p_val = predict_loader(model, loaders["val"], device, use_amp=use_amp, tta=tta_used)

    split_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {"val": (y_val, p_val)}

    # Step 2: Evaluate test ONLY after model and TTA choices are finalized
    if evaluate_test:
        y_test, p_test = predict_loader(model, loaders["test"], device, use_amp=use_amp, tta=tta_used)
        split_outputs["test"] = (y_test, p_test)

    splits_metrics: dict[str, Any] = {}
    artifacts: dict[str, str | None] = {}

    for split_name, (y_true, probs) in split_outputs.items():
        metrics = _compute_split_metrics(y_true, probs, classes)
        splits_metrics[split_name] = metrics

        y_pred = probs.argmax(axis=1)
        _, cm_path = plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            classes=classes,
            title=f"Confusion Matrix — {split_name} ({arch}, TTA={tta_used})",
            out_path=eval_dir / f"confusion_matrix_{split_name}.png",
        )
        artifacts[f"confusion_matrix_{split_name}"] = str(cm_path.resolve())

        split_df = df[df["split"] == split_name].reset_index(drop=True).copy()
        split_df["pred"] = [classes[int(i)] for i in y_pred]
        split_df["conf"] = probs.max(axis=1).astype(float)
        for idx, cls_name in enumerate(classes):
            split_df[f"p_{cls_name}"] = probs[:, idx].astype(float)
        split_df["correct"] = split_df["label"] == split_df["pred"]

        drop_cols = [c for c in ("md5", "y", "split", "dhash") if c in split_df.columns]
        pred_csv_path = eval_dir / f"predictions_{split_name}.csv"
        split_df.drop(columns=drop_cols).to_csv(pred_csv_path, index=False)
        artifacts[f"predictions_{split_name}"] = str(pred_csv_path.resolve())

        errors_df = split_df[~split_df["correct"]].sort_values("conf", ascending=False)
        err_grid = _save_error_grid(errors_df, eval_dir / f"errors_{split_name}.jpg")
        artifacts[f"errors_{split_name}"] = str(err_grid.resolve()) if err_grid else None

    # Optional training curve check from run directory
    history_df: pd.DataFrame | None = None
    history_csv = Path(checkpoint_path).resolve().parent / "history.csv"
    if history_csv.exists():
        history_df = pd.read_csv(history_csv)
        curves_copy = plot_training_curves(
            history_df=history_df,
            best_epoch=ckpt_epoch if ckpt_epoch > 0 else int(history_df["epoch"].iloc[-1]),
            out_path=eval_dir / "training_curves.png",
        )
        artifacts["training_curves"] = str(curves_copy.resolve())

    diagnostics = _diagnose_training_and_eval(
        history_df=history_df,
        split_metrics=splits_metrics,
        train_df=df[df["split"] == "train"],
        classes=classes,
    )

    report: dict[str, Any] = {
        "arch": arch,
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_epoch": ckpt_epoch,
        "classes": classes,
        "tta_used": tta_used,
        "tta_policy": tta_policy,
        "val_tta_comparison": val_tta_comparison,
        "splits": splits_metrics,
        "diagnostics": diagnostics,
        "artifacts": artifacts,
    }

    report_json_path = write_json(eval_dir / "evaluation_report.json", report)
    report_md_path = eval_dir / "evaluation_report.md"
    report_md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    report["artifacts"]["report_json"] = str(report_json_path.resolve())
    report["artifacts"]["report_md"] = str(report_md_path.resolve())
    write_json(report_json_path, report)

    logger.info("Saved evaluation report to %s", report_md_path)
    return report
