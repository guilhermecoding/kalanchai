"""Configuration management for GEPIT Bean Disease AI experiments."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_SOURCES = {"ibean_official", "huggingface", "kaggle", "local"}
SUPPORTED_EVAL_MODES = {"direct", "center_crop"}
SUPPORTED_ARCHS = {
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "resnet18",
    "convnext_tiny",
}


@dataclass
class ExperimentConfig:
    """Centralized, serializable configuration for data, training, evaluation, and export."""

    project_name: str = "gepit-bean-disease-ai"

    # Dataset configuration
    dataset_source: str = "ibean_official"
    data_root: str | None = None
    data_dir: str = "data/ibean"
    kaggle_slug: str = "therealoise/bean-disease-dataset"
    out_dir: str = "outputs/mobilenetv3_small"
    checkpoint_dir: str = "checkpoints"
    seed: int = 42

    # Preprocessing and augmentation
    img_size: int = 224
    eval_resize_mode: str = "direct"
    resize_eval: int = 256
    rotation_degrees: float = 20.0
    crop_scale_min: float = 0.70
    crop_scale_max: float = 1.00
    color_jitter_brightness: float = 0.25
    color_jitter_contrast: float = 0.25
    color_jitter_saturation: float = 0.20
    color_jitter_hue: float = 0.02
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Splitting and data integrity
    val_frac: float = 0.15
    test_frac: float = 0.15
    drop_cross_split_dupes: bool = True
    check_near_duplicates: bool = True
    dhash_threshold: int = 4

    # Model architecture
    arch: str = "mobilenet_v3_small"
    pretrained: bool = True
    dropout: float = 0.2
    freeze_backbone_epochs: int = 0

    # Training hyperparameters
    batch_size: int = 32
    num_workers: int | None = None
    epochs: int = 30
    warmup_epochs: int = 2
    lr_backbone: float = 3e-4
    lr_head: float = 3e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    grad_clip_norm: float | None = 1.0
    patience: int = 8
    use_amp: bool = True
    use_class_weights: bool = False

    # Optional dataset size limits (useful for fast smoke tests)
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None

    # Evaluation and ONNX export
    tta: bool = False
    auto_select_tta: bool = False
    onnx_opset: int = 18
    onnx_filename: str = "mobilenetv3_small_beans.onnx"

    def __post_init__(self) -> None:
        self.mean = tuple(float(v) for v in self.mean)  # type: ignore[assignment]
        self.std = tuple(float(v) for v in self.std)  # type: ignore[assignment]
        self.validate()

    def validate(self) -> None:
        """Validate configuration invariants early to fail fast on invalid settings."""
        if self.dataset_source not in SUPPORTED_SOURCES:
            raise ValueError(
                f"Unsupported dataset_source={self.dataset_source!r}. "
                f"Choose from {sorted(SUPPORTED_SOURCES)}."
            )
        if self.eval_resize_mode not in SUPPORTED_EVAL_MODES:
            raise ValueError(
                f"Unsupported eval_resize_mode={self.eval_resize_mode!r}. "
                f"Choose from {sorted(SUPPORTED_EVAL_MODES)}."
            )
        if self.arch not in SUPPORTED_ARCHS:
            raise ValueError(
                f"Unsupported arch={self.arch!r}. Choose from {sorted(SUPPORTED_ARCHS)}."
            )
        if self.img_size <= 0:
            raise ValueError("img_size must be positive.")
        if self.eval_resize_mode == "center_crop" and self.resize_eval < self.img_size:
            raise ValueError("resize_eval must be >= img_size when eval_resize_mode='center_crop'.")
        if not (0.0 < self.crop_scale_min <= self.crop_scale_max <= 1.0):
            raise ValueError("crop_scale_min and crop_scale_max must satisfy 0 < min <= max <= 1.")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive integers.")
        if self.warmup_epochs < 0:
            raise ValueError("warmup_epochs cannot be negative.")
        if self.freeze_backbone_epochs < 0:
            raise ValueError("freeze_backbone_epochs cannot be negative.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1).")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1).")
        if self.val_frac + self.test_frac >= 1.0:
            raise ValueError("val_frac + test_frac must be < 1.0.")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each have 3 RGB channel values.")

    def resolved_num_workers(self) -> int:
        """Return safe DataLoader worker count for the current OS."""
        if self.num_workers is not None:
            return int(self.num_workers)
        # Windows multiprocessing in interactive/Jupyter environments frequently fails with > 0 workers.
        return 0 if os.name == "nt" else 2

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a JSON/YAML-safe dictionary."""
        data = asdict(self)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data

    def save(self, path: str | Path) -> Path:
        """Persist configuration as YAML or JSON depending on file extension."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if target.suffix.lower() in {".yaml", ".yml"}:
            target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        """Construct an ExperimentConfig from a dictionary, rejecting unknown keys."""
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(raw.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown configuration fields: {unknown}")
        return cls(**raw)

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
        """Load configuration from a YAML or JSON file and apply optional CLI overrides."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Configuration file not found: {src}")
        text = src.read_text(encoding="utf-8")
        if src.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        if overrides:
            for key, value in overrides.items():
                if value is not None:
                    data[key] = value
        return cls.from_dict(data)
