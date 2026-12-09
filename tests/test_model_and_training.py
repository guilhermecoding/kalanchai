"""Tests for modular CNN models, checkpoint serialization, training smoke test, and resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_dataset_index
from bean_disease.models import (
    build_model,
    build_parameter_groups,
    load_checkpoint,
    save_checkpoint,
    set_backbone_trainable,
)
from bean_disease.training import train_model
from bean_disease.utils import seed_everything


def _build_mock_dataset(root: Path) -> Path:
    classes = ["angular_leaf_spot", "bean_rust", "healthy"]
    seed = 100
    for split, n_per_class in (("train", 4), ("val", 2), ("test", 2)):
        for c_idx, cls_name in enumerate(classes):
            for i in range(n_per_class):
                seed += 1
                rng = np.random.default_rng(seed)
                arr = rng.integers(20, 220, size=(96, 96, 3), dtype=np.uint8)
                arr[:, :, c_idx] = np.clip(arr[:, :, c_idx].astype(np.int32) + 40, 0, 255).astype(np.uint8)
                out_file = root / split / cls_name / f"sample_{i}.png"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr, mode="RGB").save(out_file)
    return root


def test_modular_architectures_forward_and_param_groups() -> None:
    x = torch.randn(2, 3, 128, 128)
    for arch in ("mobilenet_v3_small", "resnet18", "efficientnet_b0"):
        model = build_model(arch=arch, num_classes=3, pretrained=False, dropout=0.2)
        logits = model(x)
        assert tuple(logits.shape) == (2, 3)

        groups = build_parameter_groups(model, arch, lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4)
        names = {g["name"] for g in groups}
        assert "head_decay" in names and "backbone_decay" in names
        for g in groups:
            if g["name"].endswith("no_decay"):
                assert g["weight_decay"] == 0.0

        set_backbone_trainable(model, arch, trainable=False)
        trainable_frozen = sum(p.numel() for p in model.parameters() if p.requires_grad)
        set_backbone_trainable(model, arch, trainable=True)
        trainable_full = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert 0 < trainable_frozen < trainable_full


def test_checkpoint_roundtrip_handles_numpy_scalars(tmp_path: Path) -> None:
    model = build_model("mobilenet_v3_small", num_classes=3, pretrained=False)
    ckpt_path = tmp_path / "test_ckpt.pt"
    save_checkpoint(
        ckpt_path,
        {
            "arch": "mobilenet_v3_small",
            "state_dict": model.state_dict(),
            "classes": ["angular_leaf_spot", "bean_rust", "healthy"],
            "epoch": np.int64(3),
            "val": {"acc": np.float64(0.95), "macro_f1": np.float64(0.94)},
        },
    )
    loaded = load_checkpoint(ckpt_path, map_location="cpu")
    assert loaded["epoch"] == 3
    assert isinstance(loaded["val"]["acc"], float)


def test_training_smoke_and_resume(tmp_path: Path) -> None:
    seed_everything(42)
    data_root = _build_mock_dataset(tmp_path / "data")
    out_dir = tmp_path / "run"

    cfg = ExperimentConfig(
        dataset_source="local",
        data_root=str(data_root),
        out_dir=str(out_dir),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        arch="mobilenet_v3_small",
        pretrained=False,
        img_size=96,
        batch_size=4,
        epochs=2,
        warmup_epochs=1,
        patience=5,
        use_amp=False,
        num_workers=0,
    )
    df, classes, _ = build_dataset_index(data_root, cfg, out_dir=out_dir)
    summary1 = train_model(df=df, classes=classes, cfg=cfg, device=torch.device("cpu"), out_dir=out_dir)

    assert summary1["epochs_completed"] == 2
    assert Path(summary1["best_checkpoint"]).exists()
    assert Path(summary1["last_checkpoint"]).exists()
    assert Path(summary1["curves_png"]).exists()

    # Resume training for 1 more epoch from last.pt
    cfg.epochs = 3
    summary2 = train_model(
        df=df,
        classes=classes,
        cfg=cfg,
        device=torch.device("cpu"),
        out_dir=out_dir,
        resume_from=summary1["last_checkpoint"],
    )
    assert summary2["epochs_completed"] == 3
    hist = pd.read_csv(summary2["history_csv"])
    assert hist["epoch"].tolist() == [1, 2, 3]
