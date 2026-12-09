"""PyTorch inference engine using the exact validation preprocessing stored in checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from bean_disease.config import ExperimentConfig
from bean_disease.data import IMAGE_EXTENSIONS, build_eval_transform
from bean_disease.models import build_model, load_checkpoint
from bean_disease.utils import get_device


class BeanDiseasePredictor:
    """Load a trained `.pt` checkpoint and predict bean foliar disease probabilities."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device if isinstance(device, torch.device) else get_device(device)

        ckpt = load_checkpoint(self.checkpoint_path, map_location=self.device)
        self.classes: list[str] = list(ckpt["classes"])
        self.arch: str = str(ckpt.get("arch", ckpt.get("config", {}).get("arch", "mobilenet_v3_small")))
        self.checkpoint_epoch: int = int(ckpt.get("epoch", -1))

        raw_cfg = dict(ckpt.get("config", {}))
        self.cfg = ExperimentConfig.from_dict(raw_cfg) if raw_cfg else ExperimentConfig(arch=self.arch)
        self.transform = build_eval_transform(self.cfg)

        self.model = build_model(
            arch=self.arch,
            num_classes=len(self.classes),
            pretrained=False,
            dropout=self.cfg.dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_pil(self, image: Image.Image, tta: bool = False) -> dict[str, Any]:
        """Predict disease class and full probability distribution for a PIL image."""
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        views = [tensor, tensor.flip(3), tensor.flip(2)] if tta else [tensor]
        probs = torch.stack([self.model(v).float().softmax(dim=1) for v in views]).mean(dim=0)[0]
        probs_list = [float(p) for p in probs.cpu().tolist()]

        ranked = sorted(
            zip(self.classes, probs_list),
            key=lambda item: item[1],
            reverse=True,
        )
        top_class, top_conf = ranked[0]
        return {
            "predicted_class": top_class,
            "confidence": float(top_conf),
            "probabilities": {cls_name: float(prob) for cls_name, prob in ranked},
            "tta_used": bool(tta),
            "arch": self.arch,
            "checkpoint_epoch": self.checkpoint_epoch,
        }

    def predict_image(self, image_path: str | Path, tta: bool = False) -> dict[str, Any]:
        """Load an image file from disk and return its classification result."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            result = self.predict_pil(img, tta=tta)
        result["image_path"] = str(path.resolve())
        return result

    def predict_directory(self, directory: str | Path, tta: bool = False) -> list[dict[str, Any]]:
        """Predict all supported image files inside a directory."""
        root = Path(directory)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")
        files = [
            p for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
        ]
        if not files:
            raise RuntimeError(f"No supported image files found in {root}")
        return [self.predict_image(p, tta=tta) for p in files]
