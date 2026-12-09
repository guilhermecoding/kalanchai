"""Image preprocessing, augmentation, and PyTorch/ONNX-parity transformation utilities."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from bean_disease.config import ExperimentConfig


class EXIFTranspose:
    """Apply EXIF orientation metadata and enforce 3-channel RGB mode."""

    def __call__(self, img: Image.Image) -> Image.Image:
        return ImageOps.exif_transpose(img).convert("RGB")


class ReflectPadRandomRotation:
    """Rotate a PIL image without introducing black triangular border artifacts."""

    def __init__(self, degrees: float) -> None:
        self.degrees = float(degrees)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.degrees <= 0:
            return img
        w, h = img.size
        angle = float(np.random.uniform(-self.degrees, self.degrees))
        rad = math.radians(abs(angle))
        pad = max(1, int(math.ceil(0.5 * max(w, h) * math.sin(rad))))
        # Reflection padding requires pad < min(w, h)
        pad = min(pad, max(1, min(w, h) - 1))
        padded = TF.pad(img, padding=pad, padding_mode="reflect")
        rotated = TF.rotate(padded, angle=angle, interpolation=T.InterpolationMode.BILINEAR)
        return TF.center_crop(rotated, output_size=[h, w])


def build_train_transform(cfg: ExperimentConfig) -> T.Compose:
    """Build training-only augmentation pipeline preserving foliar color cues and leaf integrity."""
    ops: list[object] = [EXIFTranspose()]
    if cfg.rotation_degrees > 0:
        ops.append(ReflectPadRandomRotation(cfg.rotation_degrees))
    ops.extend(
        [
            T.RandomResizedCrop(
                cfg.img_size,
                scale=(cfg.crop_scale_min, cfg.crop_scale_max),
                ratio=(0.85, 1.15),
                interpolation=T.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ColorJitter(
                brightness=cfg.color_jitter_brightness,
                contrast=cfg.color_jitter_contrast,
                saturation=cfg.color_jitter_saturation,
                hue=cfg.color_jitter_hue,
            ),
            T.ToTensor(),
            T.Normalize(mean=cfg.mean, std=cfg.std),
        ]
    )
    return T.Compose(ops)


def build_eval_transform(cfg: ExperimentConfig) -> T.Compose:
    """Build deterministic validation/test/inference transform matching ONNX preprocessing."""
    ops: list[object] = [EXIFTranspose()]
    if cfg.eval_resize_mode == "direct":
        ops.append(
            T.Resize(
                (cfg.img_size, cfg.img_size),
                interpolation=T.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    elif cfg.eval_resize_mode == "center_crop":
        ops.append(
            T.Resize(
                cfg.resize_eval,
                interpolation=T.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
        ops.append(T.CenterCrop(cfg.img_size))
    else:
        raise ValueError(f"Unsupported eval_resize_mode: {cfg.eval_resize_mode!r}")

    ops.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=cfg.mean, std=cfg.std),
        ]
    )
    return T.Compose(ops)


def preprocess_pil_numpy(
    img: Image.Image,
    img_size: int = 224,
    eval_resize_mode: str = "direct",
    resize_eval: int = 256,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Pure Pillow + NumPy preprocessing matching `build_eval_transform` with float32 NCHW output.

    Uses Pillow BILINEAR resampling (identical to torchvision's PIL Resize path) so standalone
    ONNX Runtime inference reproduces PyTorch logits accurately.
    """
    rgb = ImageOps.exif_transpose(img).convert("RGB")

    if eval_resize_mode == "direct":
        rgb = rgb.resize((img_size, img_size), resample=Image.Resampling.BILINEAR)
    elif eval_resize_mode == "center_crop":
        w, h = rgb.size
        if w <= h:
            new_w = resize_eval
            new_h = int(resize_eval * h / w)
        else:
            new_h = resize_eval
            new_w = int(resize_eval * w / h)
        rgb = rgb.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        left = int(round((new_w - img_size) / 2.0))
        top = int(round((new_h - img_size) / 2.0))
        rgb = rgb.crop((left, top, left + img_size, top + img_size))
    else:
        raise ValueError(f"Unsupported eval_resize_mode: {eval_resize_mode!r}")

    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # HWC in [0, 1]
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)
