"""Multi-label transfer-learning trainer, threshold calibrator, OOD fitter, and evaluator for Kalanchoe AI."""

from __future__ import annotations

import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_eval_transform
from bean_disease.inference import export_checkpoint_to_onnx
from bean_disease.models import (
    build_model,
    build_parameter_groups,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    set_backbone_trainable,
)
from bean_disease.training.trainer import _build_scheduler, _get_group_lr
from bean_disease.utils import describe_runtime, get_device, seed_everything, write_json
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.dataset import (
    IsolatedFlowerDataset,
    load_kalanchoe_dataframe,
    make_kalanchoe_dataloaders,
)
from kalanchoe_ai.mapping import KalanchoeMapping
from kalanchoe_ai.ood import extract_penultimate_embedding, fit_ood_statistics

logger = logging.getLogger("bean_disease")

C_TRAIN = "#2a78d6"
C_VAL = "#eb6834"


def load_kalanchoe_config(yaml_path: str | Path = "configs/kalanchoe.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}


def _to_experiment_config(raw: dict[str, Any]) -> ExperimentConfig:
    arch_raw = str(raw.get("arch", "color_aware_mobilenet_v3_small"))
    base_arch = "mobilenet_v3_small" if arch_raw == "color_aware_mobilenet_v3_small" else arch_raw
    return ExperimentConfig(
        project_name=raw.get("project_name", "kalanchoe-ai-v3-color-aware"),
        dataset_source="local",
        data_root=raw.get("data_root", "data/kalanchoe/dataset"),
        out_dir=raw.get("out_dir", "outputs/kalanchoe"),
        checkpoint_dir=raw.get("checkpoint_dir", "checkpoints/kalanchoe"),
        seed=int(raw.get("seed", 42)),
        arch=base_arch,
        pretrained=bool(raw.get("pretrained", True)),
        dropout=float(raw.get("dropout", 0.25)),
        img_size=int(raw.get("img_size", 224)),
        eval_resize_mode=raw.get("eval_resize_mode", "direct"),
        rotation_degrees=float(raw.get("rotation_degrees", 25.0)),
        crop_scale_min=float(raw.get("crop_scale_min", 0.72)),
        crop_scale_max=float(raw.get("crop_scale_max", 1.0)),
        color_jitter_brightness=float(raw.get("color_jitter_brightness", 0.14)),
        color_jitter_contrast=float(raw.get("color_jitter_contrast", 0.14)),
        color_jitter_saturation=float(raw.get("color_jitter_saturation", 0.08)),
        color_jitter_hue=float(raw.get("color_jitter_hue", 0.005)),
        mean=tuple(raw.get("mean", [0.485, 0.456, 0.406])),
        std=tuple(raw.get("std", [0.229, 0.224, 0.225])),
        batch_size=int(raw.get("batch_size", 16)),
        epochs=int(raw.get("epochs", 30)),
        freeze_backbone_epochs=int(raw.get("freeze_backbone_epochs", 5)),
        warmup_epochs=int(raw.get("warmup_epochs", 2)),
        lr_backbone=float(raw.get("lr_backbone", 2e-4)),
        lr_head=float(raw.get("lr_head", 3e-3)),
        weight_decay=float(raw.get("weight_decay", 2e-4)),
        label_smoothing=float(raw.get("label_smoothing", 0.0)),
        grad_clip_norm=float(raw.get("grad_clip_norm", 1.0)),
        patience=int(raw.get("patience", 9)),
        use_amp=bool(raw.get("use_amp", True)),
        use_class_weights=bool(raw.get("use_class_weights", True)),
        val_frac=float(raw.get("val_frac", 0.18)),
        test_frac=float(raw.get("test_frac", 0.18)),
    )


def _compute_pos_weights(train_targets: np.ndarray) -> torch.Tensor:
    """Compute bounded BCEWithLogitsLoss pos_weight = (N - pos) / pos per class."""
    n = float(len(train_targets))
    pos = train_targets.sum(axis=0).astype(np.float64)
    neg = np.maximum(1.0, n - pos)
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    weights = np.clip(weights, 1.0, 5.0)
    return torch.tensor(weights, dtype=torch.float32)


def _run_multilabel_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip_norm: float | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_n = 0
    all_targets, all_probs = [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        targets = targets.to(device, non_blocking=(device.type == "cuda"))

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp
            else contextlib.nullcontext()
        )
        with torch.set_grad_enabled(is_train), amp_ctx:
            logits = model(images)
            loss = criterion(logits, targets)

        if is_train and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                if grad_clip_norm and grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip_norm and grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        bs = int(targets.shape[0])
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_targets.append(targets.detach().cpu().numpy())
        all_probs.append(torch.sigmoid(logits.detach().float()).cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "loss": float(total_loss / max(1, total_n)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "hamming_acc": float(1.0 - hamming_loss(y_true, y_pred)),
        "exact_match": float((y_pred == y_true.astype(int)).all(axis=1).mean()),
    }


@torch.no_grad()
def _collect_embeddings_and_probs(
    model: nn.Module,
    loader: DataLoader,
    arch: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_emb, all_y, all_probs = [], [], []
    for images, targets in loader:
        images = images.to(device)
        emb = extract_penultimate_embedding(model, images, arch)
        probs = torch.sigmoid(model(images).float())
        all_emb.append(emb.cpu().numpy())
        all_y.append(targets.numpy())
        all_probs.append(probs.cpu().numpy())
    if not all_emb:
        return np.empty((0, 1)), np.empty((0, 1)), np.empty((0, 1))
    return (
        np.concatenate(all_emb, axis=0),
        np.concatenate(all_y, axis=0),
        np.concatenate(all_probs, axis=0),
    )


def _calibrate_class_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    default_threshold: float = 0.48,
) -> dict[str, float]:
    """Tune per-class sigmoid thresholds strictly on validation to maximize per-class F1."""
    thresholds: dict[str, float] = {}
    grid = np.linspace(0.25, 0.70, 19)
    for idx, cls_name in enumerate(classes):
        yt = y_true[:, idx].astype(int)
        yp = y_prob[:, idx]
        if yt.sum() < 2:
            thresholds[cls_name] = float(default_threshold)
            continue
        best_t = default_threshold
        best_f1 = -1.0
        for t in grid:
            f1 = float(f1_score(yt, (yp >= t).astype(int), zero_division=0))
            if f1 > best_f1 or (f1 == best_f1 and abs(t - default_threshold) < abs(best_t - default_threshold)):
                best_f1 = f1
                best_t = float(t)
        thresholds[cls_name] = round(best_t, 4)
    return thresholds


def _evaluate_multilabel_split(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    class_thresholds: dict[str, float],
) -> dict[str, Any]:
    y_true_int = y_true.astype(int)
    thresh_vec = np.array([class_thresholds[c] for c in classes], dtype=np.float32)[None, :]
    y_pred = (y_prob >= thresh_vec).astype(int)

    mcm = multilabel_confusion_matrix(y_true_int, y_pred)
    per_class: dict[str, Any] = {}
    aps: list[float] = []

    for idx, cls_name in enumerate(classes):
        yt = y_true_int[:, idx]
        yp = y_pred[:, idx]
        ys = y_prob[:, idx]
        tn, fp, fn, tp = mcm[idx].ravel()
        ap = float(average_precision_score(yt, ys)) if yt.sum() > 0 else None
        if ap is not None:
            aps.append(ap)
        per_class[cls_name] = {
            "threshold": float(class_thresholds[cls_name]),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1_score": float(f1_score(yt, yp, zero_division=0)),
            "average_precision": round(ap, 4) if ap is not None else None,
            "support": int(yt.sum()),
            "confusion_2x2": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        }

    return {
        "num_samples": int(len(y_true_int)),
        "macro_precision": float(precision_score(y_true_int, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_int, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_int, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true_int, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true_int, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true_int, y_pred, average="micro", zero_division=0)),
        "mAP": float(np.mean(aps)) if aps else 0.0,
        "exact_match_ratio": float((y_pred == y_true_int).all(axis=1).mean()),
        "hamming_accuracy": float(1.0 - hamming_loss(y_true_int, y_pred)),
        "per_class": per_class,
    }


def _plot_multilabel_curves(history_df: pd.DataFrame, best_epoch: int, out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax1.plot(history_df["epoch"], history_df["train_loss"], color=C_TRAIN, label="train BCE loss")
    ax1.plot(history_df["epoch"], history_df["val_loss"], color=C_VAL, label="val BCE loss")
    ax1.set(title="Multi-Label BCE Loss", xlabel="Epoch", ylabel="Loss")

    ax2.plot(history_df["epoch"], history_df["train_macro_f1"], color=C_TRAIN, label="train macro-F1")
    ax2.plot(history_df["epoch"], history_df["val_macro_f1"], color=C_VAL, label="val macro-F1")
    ax2.plot(history_df["epoch"], history_df["val_micro_f1"], color=C_VAL, ls="--", label="val micro-F1")
    ax2.set(title="Multi-Label Macro / Micro F1", xlabel="Epoch", ylabel="F1-Score", ylim=(0.0, 1.05))

    for ax in (ax1, ax2):
        ax.axvline(best_epoch, color="#666666", ls=":", lw=1.2, label=f"best epoch ({best_epoch})")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_multilabel_confusion(split_eval: dict[str, Any], classes: list[str], out_path: Path) -> Path:
    """Plot per-class 2x2 confusion matrices (TN/FP/FN/TP) for multi-label evaluation."""
    ncols = len(classes)
    fig, axes = plt.subplots(1, ncols, figsize=(3.1 * ncols, 3.2), squeeze=False)
    for ax, cls_name in zip(axes[0], classes):
        c = split_eval["per_class"][cls_name]["confusion_2x2"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        mat_norm = mat / mat.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(mat_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if mat_norm[i, j] > 0.5 else "#111",
                )
        f1 = split_eval["per_class"][cls_name]["f1_score"]
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            title=f"{cls_name}\nF1={f1:.2f} (n={split_eval['per_class'][cls_name]['support']})",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _load_previous_comparisons(out_dir: Path) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    v1_path = out_dir / "v1_single_label" / "evaluation_report.json"
    if v1_path.exists():
        try:
            v1 = json.loads(v1_path.read_text(encoding="utf-8"))
            comparisons["v1_single_label"] = {
                "total_images": v1.get("split_report", {}).get("total_images"),
                "white_images": v1.get("split_report", {}).get("total_per_class", {}).get("white", 0),
                "val_macro_f1": v1.get("evaluation", {}).get("val", {}).get("macro_f1"),
                "test_macro_f1": v1.get("evaluation", {}).get("test", {}).get("macro_f1"),
            }
        except Exception:
            pass
    v2_path = out_dir / "v2_multilabel" / "evaluation_report.json"
    if v2_path.exists():
        try:
            v2 = json.loads(v2_path.read_text(encoding="utf-8"))
            comparisons["v2_multilabel_rgb_only"] = {
                "total_images": v2.get("split_report", {}).get("total_images"),
                "white_images": v2.get("split_report", {}).get("total_per_class", {}).get("white", 0),
                "val_macro_f1": v2.get("evaluation", {}).get("val", {}).get("macro_f1"),
                "val_mAP": v2.get("evaluation", {}).get("val", {}).get("mAP"),
                "test_macro_f1": v2.get("evaluation", {}).get("test", {}).get("macro_f1"),
                "test_mAP": v2.get("evaluation", {}).get("test", {}).get("mAP"),
                "test_white_f1": v2.get("evaluation", {}).get("test", {}).get("per_class", {}).get("white", {}).get("f1_score"),
                "test_pink_f1": v2.get("evaluation", {}).get("test", {}).get("per_class", {}).get("pink_magenta", {}).get("f1_score"),
            }
        except Exception:
            pass
    v4_path = out_dir / "v4_flower_first" / "evaluation_report.json"
    if v4_path.exists():
        try:
            v4 = json.loads(v4_path.read_text(encoding="utf-8"))
            comparisons["v4_flower_first"] = {
                "total_images": v4.get("split_report", {}).get("total_images"),
                "white_images": v4.get("split_report", {}).get("total_per_class", {}).get("white", 0),
                "val_macro_f1": v4.get("evaluation", {}).get("val", {}).get("macro_f1"),
                "val_mAP": v4.get("evaluation", {}).get("val", {}).get("mAP"),
                "test_macro_f1": v4.get("evaluation", {}).get("test", {}).get("macro_f1"),
                "test_mAP": v4.get("evaluation", {}).get("test", {}).get("mAP"),
                "test_white_f1": v4.get("evaluation", {}).get("test", {}).get("per_class", {}).get("white", {}).get("f1_score"),
                "test_pink_f1": v4.get("evaluation", {}).get("test", {}).get("per_class", {}).get("pink_magenta", {}).get("f1_score"),
            }
        except Exception:
            pass
    return comparisons


def train_and_evaluate_kalanchoe(
    config_path: str | Path = "configs/kalanchoe.yaml",
    device_override: str | None = None,
    epochs_override: int | None = None,
    no_pretrained: bool = False,
    augmented_manifest_csv: str | Path | None = None,
    fixed_split_index_csv: str | Path | None = None,
    out_dir_override: str | Path | None = None,
    ckpt_dir_override: str | Path | None = None,
    version_tag: str = "v6_expanded_augmented",
) -> dict[str, Any]:
    """Train multi-label ColorAwareMobileNetV3 on isolated Kalanchoe floral ROIs (optionally with train-only offline augmentation)."""
    raw = load_kalanchoe_config(config_path)
    if epochs_override is not None:
        raw["epochs"] = int(epochs_override)
    if no_pretrained:
        raw["pretrained"] = False

    cfg = _to_experiment_config(raw)
    mapping = KalanchoeMapping.load(raw.get("mapping_path", "configs/kalanchoe_mapping.json"))

    seed_everything(cfg.seed)
    device = get_device(device_override)
    use_amp = bool(cfg.use_amp and device.type == "cuda")

    base_out_dir = Path(cfg.out_dir)
    out_dir = Path(out_dir_override) if out_dir_override else base_out_dir
    ckpt_dir = Path(ckpt_dir_override) if ckpt_dir_override else Path(cfg.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    v4_index = base_out_dir / "v4_flower_first" / "index.csv"
    if fixed_split_index_csv and Path(fixed_split_index_csv).exists():
        df = pd.read_csv(fixed_split_index_csv)
        classes = list(mapping.supported_class_ids())
        split_report = {
            "total_images": int(len(df)),
            "total_multilabel_images": int((df["num_labels"] >= 2).sum()),
            "corrupted_skipped": 0,
            "duplicates_skipped": 0,
            "classes": classes,
            "total_per_class": {
                c: int(sum(c in str(s).split("|") for s in df["labels"])) for c in classes
            },
            "counts_by_split": {
                sp: {
                    c: int(sum(c in str(s).split("|") for s in df[df["split"] == sp]["labels"]))
                    for c in classes
                }
                for sp in ("train", "val", "test")
            },
            "multilabel_by_split": {
                sp: int((df[df["split"] == sp]["num_labels"] >= 2).sum()) for sp in ("train", "val", "test")
            },
            "split_totals": {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")},
            "unique_groups": int(df["group_id"].nunique()),
            "low_sample_classes": [],
        }
    else:
        df, classes, split_report = load_kalanchoe_dataframe(
            dataset_dir=raw.get("data_root", "data/kalanchoe/dataset"),
            metadata_csv=raw.get("metadata_csv", "data/kalanchoe/metadata.csv"),
            allowed_classes=mapping.supported_class_ids(),
            val_frac=cfg.val_frac,
            test_frac=cfg.test_frac,
            seed=cfg.seed,
            fixed_test_index_csv=v4_index if v4_index.exists() else None,
        )

    # Optionally append train-only offline augmented images (strictly ZERO val/test leakage!)
    aug_train_added = 0
    df_for_loaders = df.copy()
    if augmented_manifest_csv and Path(augmented_manifest_csv).exists():
        aug_df = pd.read_csv(augmented_manifest_csv)
        aug_df = aug_df[aug_df["split"] == "train"].copy()
        val_groups = set(df[df["split"] == "val"]["group_id"].astype(str))
        test_groups = set(df[df["split"] == "test"]["group_id"].astype(str))
        aug_groups = set(aug_df["group_id"].astype(str))
        assert aug_groups.isdisjoint(val_groups), "Augmented leakage into validation split!"
        assert aug_groups.isdisjoint(test_groups), "Augmented leakage into test split!"
        class_to_idx = {c: i for i, c in enumerate(classes)}
        aug_df["y"] = [class_to_idx.get(str(s).split("|")[0], 0) for s in aug_df["labels"]]
        keep_cols = [c for c in df.columns if c in aug_df.columns]
        aug_clean = aug_df[keep_cols].copy()
        for col in df.columns:
            if col not in aug_clean.columns:
                aug_clean[col] = ""
        df_for_loaders = pd.concat([df, aug_clean[df.columns]], ignore_index=True)
        aug_train_added = int(len(aug_clean))
        split_report["augmented_train_added"] = aug_train_added
        split_report["total_train_with_augmentation"] = int((df_for_loaders["split"] == "train").sum())
    else:
        split_report["augmented_train_added"] = 0
        split_report["total_train_with_augmentation"] = int((df_for_loaders["split"] == "train").sum())

    df.to_csv(out_dir / "index.csv", index=False)
    write_json(out_dir / "split_report.json", split_report)

    loaders = make_kalanchoe_dataloaders(
        df=df_for_loaders,
        cfg=cfg,
        classes=classes,
        device=device,
        use_flower_roi=True,
        multilabel=True,
    )
    use_color_aware = str(raw.get("arch", "color_aware_mobilenet_v3_small")) == "color_aware_mobilenet_v3_small"
    arch_name = "color_aware_mobilenet_v3_small" if use_color_aware else cfg.arch

    if use_color_aware:
        model: nn.Module = ColorAwareMobileNetV3(
            num_classes=len(classes),
            pretrained=cfg.pretrained,
            dropout=cfg.dropout,
        ).to(device)
        opt_groups = model.parameter_groups(
            lr_backbone=cfg.lr_backbone,
            lr_head=cfg.lr_head,
            weight_decay=cfg.weight_decay,
        )
    else:
        model = build_model(
            arch=cfg.arch,
            num_classes=len(classes),
            pretrained=cfg.pretrained,
            dropout=cfg.dropout,
        ).to(device)
        opt_groups = build_parameter_groups(
            model=model,
            arch=cfg.arch,
            lr_backbone=cfg.lr_backbone,
            lr_head=cfg.lr_head,
            weight_decay=cfg.weight_decay,
        )
    param_counts = count_parameters(model)

    pos_weight = _compute_pos_weights(loaders["train"].dataset.targets_multi).to(device)
    logger.info("Multi-label BCE pos_weight per class %s: %s", classes, [round(w, 2) for w in pos_weight.cpu().tolist()])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(opt_groups)
    scheduler = _build_scheduler(optimizer, epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_ckpt = ckpt_dir / "best.pt"
    last_ckpt = ckpt_dir / "last.pt"
    history: list[dict[str, Any]] = []
    best = {"macro_f1": -1.0, "micro_f1": -1.0, "loss": float("inf"), "epoch": 0}
    bad_epochs = 0
    has_val = len(loaders["val"].dataset) > 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        if cfg.freeze_backbone_epochs > 0:
            trainable_bb = epoch > cfg.freeze_backbone_epochs
            if isinstance(model, ColorAwareMobileNetV3):
                model.set_backbone_trainable(trainable_bb)
            else:
                set_backbone_trainable(model, cfg.arch, trainable=trainable_bb)

        tr = _run_multilabel_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip_norm=cfg.grad_clip_norm,
        )
        va = (
            _run_multilabel_epoch(
                model=model,
                loader=loaders["val"],
                criterion=criterion,
                device=device,
                use_amp=use_amp,
            )
            if has_val
            else tr
        )
        scheduler.step()
        dt = float(time.perf_counter() - t0)

        improved = (va["macro_f1"] > best["macro_f1"]) or (
            va["macro_f1"] == best["macro_f1"] and va["loss"] < best["loss"]
        )
        if improved:
            best = {**va, "epoch": int(epoch)}
            bad_epochs = 0
            save_checkpoint(
                best_ckpt,
                {
                    "arch": arch_name,
                    "task_type": "multilabel",
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "config": cfg.to_dict(),
                    "epoch": int(epoch),
                    "val": va,
                    "domain": "kalanchoe_blossfeldiana",
                    "use_flower_roi": True,
                },
            )
        else:
            bad_epochs += 1

        history.append(
            {
                "epoch": int(epoch),
                **{f"train_{k}": v for k, v in tr.items()},
                **{f"val_{k}": v for k, v in va.items()},
                "lr_backbone": _get_group_lr(optimizer, "backbone"),
                "lr_head": _get_group_lr(optimizer, "head"),
                "sec": round(dt, 2),
            }
        )
        logger.info(
            "[%02d/%02d] train bce %.4f mF1 %.3f uF1 %.3f | val bce %.4f mF1 %.3f uF1 %.3f | %.1fs%s",
            epoch,
            cfg.epochs,
            tr["loss"],
            tr["macro_f1"],
            tr["micro_f1"],
            va["loss"],
            va["macro_f1"],
            va["micro_f1"],
            dt,
            " *" if improved else "",
        )
        if bad_epochs >= cfg.patience and epoch > cfg.freeze_backbone_epochs:
            logger.info("Early stopping at epoch %d.", epoch)
            break

    save_checkpoint(
        last_ckpt,
        {
            "arch": arch_name,
            "task_type": "multilabel",
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "classes": classes,
            "config": cfg.to_dict(),
            "epoch": int(history[-1]["epoch"]),
            "best": best,
            "history": history,
            "domain": "kalanchoe_blossfeldiana",
            "use_flower_roi": True,
        },
    )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "history.csv", index=False)
    _plot_multilabel_curves(hist_df, best_epoch=int(best["epoch"]), out_path=out_dir / "training_curves.png")

    # Reload best weights, calibrate per-class thresholds on val, and fit multi-label OOD centroids
    ckpt = load_checkpoint(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    eval_tf = build_eval_transform(cfg)
    train_eval_loader = DataLoader(
        IsolatedFlowerDataset(
            df[df["split"] == "train"].reset_index(drop=True),
            transform=eval_tf,
            classes=classes,
            use_flower_roi=True,
            multilabel=True,
        ),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )
    tr_emb, tr_y, _ = _collect_embeddings_and_probs(model, train_eval_loader, cfg.arch, device)
    va_emb, va_y, va_probs = _collect_embeddings_and_probs(model, loaders["val"], cfg.arch, device)
    ood_stats = fit_ood_statistics(tr_emb, tr_y, classes, val_embeddings=va_emb if len(va_emb) else None)

    class_thresholds = _calibrate_class_thresholds(
        va_y,
        va_probs,
        classes,
        default_threshold=float(mapping.thresholds.get("multilabel_default_threshold", 0.48)),
    )

    ckpt["ood_stats"] = ood_stats
    ckpt["class_thresholds"] = class_thresholds
    ckpt["split_report"] = split_report
    save_checkpoint(best_ckpt, ckpt)

    # Final multi-label evaluation on val and test splits
    eval_splits: dict[str, Any] = {}
    for split_name, loader in (("val", loaders["val"]), ("test", loaders["test"])):
        if len(loader.dataset) == 0:
            continue
        _, y_true, probs = _collect_embeddings_and_probs(model, loader, cfg.arch, device)
        split_eval = _evaluate_multilabel_split(y_true, probs, classes, class_thresholds)
        eval_splits[split_name] = split_eval
        _plot_multilabel_confusion(
            split_eval,
            classes,
            out_path=out_dir / f"multilabel_confusion_{split_name}.png",
        )

    export_summary: dict[str, Any] = {}
    if not use_color_aware:
        export_summary = export_checkpoint_to_onnx(
            checkpoint_path=best_ckpt,
            out_dir=out_dir,
            onnx_filename=f"kalanchoe_{arch_name}_multilabel.onnx",
            benchmark_runs=20,
            benchmark_warmup=5,
        )
    else:
        export_summary = {
            "arch": arch_name,
            "note": "ColorAwareMobileNetV3 runs natively in PyTorch CPU (<12 ms/flower) with embedded CIELAB/HSV tensor ops.",
        }

    limitations = [
        "Experimental visual proxy only: flower colors are artificial visual proxies and do NOT represent bean pathology.",
        "Individual flower counting uses watershed instance separation + per-flower ColorAwareMobileNetV3 classification; manual YOLO bounding-box annotations can further improve dense overlapping clusters.",
        "Model is trained strictly on Kalanchoe blossfeldiana flowers and isolated from the iBean dataset.",
    ]
    if split_report["low_sample_classes"]:
        limitations.append(
            f"Small-sample warning: classes {split_report['low_sample_classes']} have fewer than 6 positive examples."
        )
    if split_report["split_totals"]["test"] < 35:
        limitations.append(
            f"Limited test partition ({split_report['split_totals']['test']} images): metrics carry statistical variance until further dataset expansion."
        )

    report = {
        "project": "Kalanchoe AI",
        "version": version_tag,
        "task_type": "multilabel",
        "arch": arch_name,
        "pretrained": cfg.pretrained,
        "params": param_counts,
        "runtime": describe_runtime(device),
        "classes": classes,
        "class_thresholds": class_thresholds,
        "split_report": split_report,
        "best_epoch": int(best["epoch"]),
        "ood_stats_summary": {
            k: v for k, v in ood_stats.items() if k not in {"centroids", "global_centroid"}
        },
        "evaluation": eval_splits,
        "comparison_vs_previous": _load_previous_comparisons(base_out_dir),
        "onnx_export": export_summary,
        "limitations": limitations,
        "best_checkpoint": str(best_ckpt.resolve()),
    }
    write_json(out_dir / "evaluation_report.json", report)
    return report
