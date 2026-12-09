"""Modular transfer-learning CNN factory with differential learning rate support."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision import models

ARCHITECTURE_INFO: dict[str, str] = {
    "mobilenet_v3_small": (
        "Default lightweight CNN (~1.52M params for 3 classes). Preserves the original GEPIT "
        "prototype, limits overfitting on iBean (~1,034 train images), and targets CPU/edge deployment."
    ),
    "mobilenet_v3_large": (
        "Higher-capacity mobile CNN (~4.2M params) with inverted residuals and SE blocks."
    ),
    "efficientnet_b0": (
        "Compound-scaled mobile CNN (~4.0M params), strong fine-grained texture baseline."
    ),
    "resnet18": (
        "Classic residual CNN baseline (~11.2M params) for controlled scientific comparison."
    ),
    "convnext_tiny": (
        "Modern pure-ConvNet baseline (~27.8M params) for upper-bound capacity comparison."
    ),
}


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Instantiate a classification CNN with a custom head for `num_classes`."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[2].p = float(dropout)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[2].p = float(dropout)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[0].p = float(dropout)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=float(dropout)), nn.Linear(in_features, num_classes))
        return model

    if arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture {arch!r}. Supported: {sorted(ARCHITECTURE_INFO.keys())}"
    )


def get_head_module(model: nn.Module, arch: str) -> nn.Module:
    """Return the newly initialized classification head module for a supported architecture."""
    if arch in {"mobilenet_v3_small", "mobilenet_v3_large"}:
        return model.classifier[3]
    if arch == "efficientnet_b0":
        return model.classifier[1]
    if arch == "resnet18":
        return model.fc
    if arch == "convnext_tiny":
        return model.classifier[2]
    raise ValueError(f"Unsupported architecture {arch!r}")


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Freeze or unfreeze backbone parameters while always keeping the classification head trainable."""
    head_ids = {id(p) for p in get_head_module(model, arch).parameters()}
    for param in model.parameters():
        if id(param) in head_ids:
            param.requires_grad = True
        else:
            param.requires_grad = bool(trainable)


def build_parameter_groups(
    model: nn.Module,
    arch: str,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Create named optimizer parameter groups with differential LR and BN/bias weight-decay exclusion."""
    head_ids = {id(p) for p in get_head_module(model, arch).parameters()}
    buckets: dict[tuple[bool, bool], list[nn.Parameter]] = {
        (False, True): [],
        (False, False): [],
        (True, True): [],
        (True, False): [],
    }
    for param in model.parameters():
        is_head = id(param) in head_ids
        apply_decay = param.ndim > 1  # Exclude 1D biases and normalization scale/shift parameters
        buckets[(is_head, apply_decay)].append(param)

    groups: list[dict[str, Any]] = []
    for (is_head, apply_decay), params in buckets.items():
        if not params:
            continue
        name = f"{'head' if is_head else 'backbone'}_{'decay' if apply_decay else 'no_decay'}"
        groups.append(
            {
                "name": name,
                "params": params,
                "lr": float(lr_head if is_head else lr_backbone),
                "weight_decay": float(weight_decay if apply_decay else 0.0),
            }
        )
    return groups


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and currently trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
