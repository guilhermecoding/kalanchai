"""Neural Flower-vs-Non-Flower Presence Verifier for Kalanchoe AI.

Distinguishes genuine *Kalanchoe blossfeldiana* floral clusters/blossoms from non-flower objects
such as wooden tables, wicker furniture, terracotta/ceramic pots, cups, walls, windows,
sunlit leaves, stems, soil, shadows, and background bokeh.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import models, transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FlowerPresenceVerifier(nn.Module):
    """Lightweight MobileNetV3-Small binary classifier: P(is_kalanchoe_flower | crop)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Linear(576, 128),
            nn.Hardswish(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.flatten(self.avgpool(self.features(x)), 1)
        return self.classifier(feats).squeeze(-1)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.features.parameters():
            p.requires_grad = bool(trainable)


def build_verifier_eval_transform(img_size: int = 128) -> T.Compose:
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_verifier_train_transform(img_size: int = 128) -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(img_size, scale=(0.72, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=20),
            T.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.015),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class LoadedFlowerVerifier:
    """Inference wrapper for FlowerPresenceVerifier."""

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/kalanchoe/flower_verifier.pt",
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.model: FlowerPresenceVerifier | None = None
        self.img_size: int = 128
        self.threshold: float = 0.55
        self.transform = build_verifier_eval_transform(self.img_size)
        self.loaded: bool = False

        if self.checkpoint_path.exists():
            self._load()

    def _load(self) -> None:
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.img_size = int(ckpt.get("img_size", 128))
        self.threshold = float(ckpt.get("threshold", 0.55))
        self.transform = build_verifier_eval_transform(self.img_size)
        model = FlowerPresenceVerifier(pretrained=False, dropout=float(ckpt.get("dropout", 0.25))).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.model = model
        self.loaded = True

    @torch.no_grad()
    def score_crops(self, crops: list[Image.Image]) -> np.ndarray:
        """Return array of probabilities P(is_kalanchoe_flower) in [0, 1] for each PIL crop."""
        if not crops:
            return np.zeros((0,), dtype=np.float32)
        if not self.loaded or self.model is None:
            return np.ones((len(crops),), dtype=np.float32)
        tensors = [self.transform(ImageOps.exif_transpose(c).convert("RGB")) for c in crops]
        batch = torch.stack(tensors, dim=0).to(self.device)
        logits = self.model(batch).float()
        return torch.sigmoid(logits).cpu().numpy()
