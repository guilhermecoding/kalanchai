"""Complete, resumable PyTorch training pipeline for bean foliar disease classification."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from bean_disease.config import ExperimentConfig
from bean_disease.data import compute_class_weights, make_dataloaders
from bean_disease.models import (
    build_model,
    build_parameter_groups,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    set_backbone_trainable,
)
from bean_disease.utils import describe_runtime, write_json

logger = logging.getLogger("bean_disease")

C_TRAIN = "#2a78d6"
C_VAL = "#eb6834"


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create LinearLR warmup chained into CosineAnnealingLR."""
    effective_warmup = min(max(0, warmup_epochs), max(0, epochs - 1))
    cosine_steps = max(1, epochs - effective_warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_steps,
        eta_min=1e-6,
    )
    if effective_warmup > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=effective_warmup,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[effective_warmup],
        )
    return cosine


def _get_group_lr(optimizer: torch.optim.Optimizer, prefix: str) -> float:
    for group in optimizer.param_groups:
        if str(group.get("name", "")).startswith(prefix):
            return float(group["lr"])
    return float(optimizer.param_groups[0]["lr"])


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip_norm: float | None = None,
    show_progress: bool = False,
) -> dict[str, float]:
    """Execute one training or validation epoch and return native Python float metrics."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    all_targets: list[torch.Tensor] = []
    all_preds: list[torch.Tensor] = []

    iterator = tqdm(
        loader,
        leave=False,
        desc="train" if is_train else "val",
        disable=not show_progress,
    )
    for images, targets in iterator:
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
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        batch_n = int(targets.shape[0])
        total_loss += float(loss.item()) * batch_n
        all_targets.append(targets.detach().cpu())
        all_preds.append(logits.detach().argmax(dim=1).cpu())

    y_true = torch.cat(all_targets).numpy()
    y_pred = torch.cat(all_preds).numpy()
    return {
        "loss": float(total_loss / max(1, len(y_true))),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def plot_training_curves(
    history_df: pd.DataFrame,
    best_epoch: int,
    out_path: str | Path,
) -> Path:
    """Plot training/validation loss and accuracy/macro-F1 curves."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "lines.linewidth": 2,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))

    ax1.plot(history_df["epoch"], history_df["train_loss"], color=C_TRAIN, label="train loss")
    ax1.plot(history_df["epoch"], history_df["val_loss"], color=C_VAL, label="val loss")
    ax1.set(title="Training vs. Validation Loss", xlabel="Epoch", ylabel="Cross-Entropy Loss")

    ax2.plot(history_df["epoch"], history_df["train_acc"], color=C_TRAIN, label="train accuracy")
    ax2.plot(history_df["epoch"], history_df["val_acc"], color=C_VAL, label="val accuracy")
    ax2.plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        color=C_VAL,
        ls="--",
        label="val macro-F1",
    )
    ax2.set(title="Accuracy and Macro-F1", xlabel="Epoch", ylabel="Score")
    ax2.set_ylim(0.0, 1.05)

    for ax in (ax1, ax2):
        ax.axvline(best_epoch, color="#666666", ls=":", lw=1.2, label=f"best epoch ({best_epoch})")
        ax.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def train_model(
    df: pd.DataFrame,
    classes: list[str],
    cfg: ExperimentConfig,
    device: torch.device,
    out_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Run complete model training with checkpointing, early stopping, and resume support."""
    run_dir = Path(out_dir or cfg.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    loaders = make_dataloaders(df, cfg, device)

    model = build_model(
        arch=cfg.arch,
        num_classes=len(classes),
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)
    param_counts = count_parameters(model)

    class_weights = None
    if cfg.use_class_weights:
        train_df = df[df["split"] == "train"]
        class_weights = compute_class_weights(train_df, len(classes)).to(device)
        logger.info("Using inverse-frequency class weights: %s", class_weights.cpu().tolist())

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        build_parameter_groups(
            model=model,
            arch=cfg.arch,
            lr_backbone=cfg.lr_backbone,
            lr_head=cfg.lr_head,
            weight_decay=cfg.weight_decay,
        )
    )
    scheduler = _build_scheduler(optimizer, epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_ckpt_path = run_dir / "best.pt"
    last_ckpt_path = run_dir / "last.pt"

    start_epoch = 1
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {
        "macro_f1": -1.0,
        "loss": float("inf"),
        "acc": 0.0,
        "epoch": 0,
    }
    bad_epochs = 0

    if resume_from is not None:
        ckpt = load_checkpoint(resume_from, map_location=device)
        if ckpt.get("classes") != classes:
            raise ValueError(
                f"Checkpoint classes {ckpt.get('classes')} do not match dataset classes {classes}."
            )
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        history = list(ckpt.get("history", []))
        best = dict(ckpt.get("best", best))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        logger.info(
            "Resumed training from %s at epoch %d (best val macro-F1=%.4f at epoch %d).",
            resume_from,
            start_epoch,
            best["macro_f1"],
            best["epoch"],
        )

    runtime_info = describe_runtime(device)
    logger.info(
        "Training %s (%.2fM params, pretrained=%s) on %s | AMP=%s | train=%d val=%d test=%d",
        cfg.arch,
        param_counts["total"] / 1e6,
        cfg.pretrained,
        runtime_info.get("gpu_name", runtime_info["device"]),
        use_amp,
        len(loaders["train"].dataset),
        len(loaders["val"].dataset),
        len(loaders["test"].dataset),
    )

    early_stopped = False
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.perf_counter()

        # Optional linear-probe warmup stage before full fine-tuning
        if cfg.freeze_backbone_epochs > 0:
            should_train_backbone = epoch > cfg.freeze_backbone_epochs
            set_backbone_trainable(model, cfg.arch, trainable=should_train_backbone)

        lr_backbone = _get_group_lr(optimizer, "backbone")
        lr_head = _get_group_lr(optimizer, "head")

        tr_metrics = _run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip_norm=cfg.grad_clip_norm,
            show_progress=show_progress,
        )
        va_metrics = _run_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            optimizer=None,
            scaler=None,
            show_progress=show_progress,
        )
        scheduler.step()
        elapsed_sec = float(time.perf_counter() - t0)

        improved = (va_metrics["macro_f1"] > best["macro_f1"]) or (
            va_metrics["macro_f1"] == best["macro_f1"] and va_metrics["loss"] < best["loss"]
        )
        if improved:
            best = {**va_metrics, "epoch": int(epoch)}
            bad_epochs = 0
            save_checkpoint(
                best_ckpt_path,
                {
                    "arch": cfg.arch,
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "config": cfg.to_dict(),
                    "epoch": int(epoch),
                    "val": va_metrics,
                },
            )
            # Mirror best checkpoint into shared checkpoints/ directory for convenience
            ckpt_mirror_dir = Path(cfg.checkpoint_dir)
            if ckpt_mirror_dir != run_dir:
                save_checkpoint(
                    ckpt_mirror_dir / f"{cfg.arch}_best.pt",
                    {
                        "arch": cfg.arch,
                        "state_dict": model.state_dict(),
                        "classes": classes,
                        "config": cfg.to_dict(),
                        "epoch": int(epoch),
                        "val": va_metrics,
                    },
                )
        else:
            bad_epochs += 1

        row: dict[str, Any] = {
            "epoch": int(epoch),
            **{f"train_{k}": v for k, v in tr_metrics.items()},
            **{f"val_{k}": v for k, v in va_metrics.items()},
            "lr_backbone": lr_backbone,
            "lr_head": lr_head,
            "sec": round(elapsed_sec, 3),
        }
        history.append(row)

        # Save full resumable state after every epoch
        save_checkpoint(
            last_ckpt_path,
            {
                "arch": cfg.arch,
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "classes": classes,
                "config": cfg.to_dict(),
                "epoch": int(epoch),
                "best": best,
                "bad_epochs": int(bad_epochs),
                "history": history,
            },
        )

        logger.info(
            "[%02d/%02d] train loss %.4f acc %.3f f1 %.3f | val loss %.4f acc %.3f f1 %.3f | "
            "lr_bb %.1e lr_hd %.1e | %.1fs%s",
            epoch,
            cfg.epochs,
            tr_metrics["loss"],
            tr_metrics["acc"],
            tr_metrics["macro_f1"],
            va_metrics["loss"],
            va_metrics["acc"],
            va_metrics["macro_f1"],
            lr_backbone,
            lr_head,
            elapsed_sec,
            " *" if improved else "",
        )

        if bad_epochs >= cfg.patience:
            early_stopped = True
            logger.info("Early stopping triggered after %d epochs without validation improvement.", cfg.patience)
            break

    history_df = pd.DataFrame(history)
    history_path = run_dir / "history.csv"
    history_df.to_csv(history_path, index=False)

    curves_path = plot_training_curves(
        history_df=history_df,
        best_epoch=int(best["epoch"]),
        out_path=run_dir / "training_curves.png",
    )

    summary = {
        "arch": cfg.arch,
        "pretrained": cfg.pretrained,
        "params": param_counts,
        "classes": classes,
        "runtime": runtime_info,
        "use_amp": use_amp,
        "epochs_completed": int(history[-1]["epoch"]) if history else 0,
        "early_stopped": early_stopped,
        "best_epoch": int(best["epoch"]),
        "best_val": {k: v for k, v in best.items() if k != "epoch"},
        "best_checkpoint": str(best_ckpt_path.resolve()),
        "last_checkpoint": str(last_ckpt_path.resolve()),
        "history_csv": str(history_path.resolve()),
        "curves_png": str(curves_path.resolve()),
    }
    write_json(run_dir / "train_summary.json", summary)
    return summary
