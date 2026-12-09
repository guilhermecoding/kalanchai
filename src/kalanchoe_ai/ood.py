"""Out-of-Distribution (OOD) and visual plausibility verification for Kalanchoe AI."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_penultimate_embedding(model: nn.Module, x: torch.Tensor, arch: str) -> torch.Tensor:
    """Extract L2-normalized penultimate feature embeddings for cosine-similarity OOD checks."""
    if hasattr(model, "extract_visual_embedding"):
        return model.extract_visual_embedding(x)

    if arch in {"mobilenet_v3_small", "mobilenet_v3_large"}:
        feats = model.features(x)
        pooled = torch.flatten(model.avgpool(feats), 1)
        return F.normalize(pooled.float(), p=2, dim=1)

    if arch == "efficientnet_b0":
        feats = model.features(x)
        pooled = torch.flatten(model.avgpool(feats), 1)
        return F.normalize(pooled.float(), p=2, dim=1)

    if arch == "resnet18":
        h = model.conv1(x)
        h = model.bn1(h)
        h = model.relu(h)
        h = model.maxpool(h)
        h = model.layer1(h)
        h = model.layer2(h)
        h = model.layer3(h)
        h = model.layer4(h)
        pooled = torch.flatten(model.avgpool(h), 1)
        return F.normalize(pooled.float(), p=2, dim=1)

    if arch == "convnext_tiny":
        feats = model.features(x)
        pooled = model.avgpool(feats)
        normed = model.classifier[1](model.classifier[0](pooled))
        return F.normalize(normed.float(), p=2, dim=1)

    raise ValueError(f"Unsupported architecture for embedding extraction: {arch!r}")


def fit_ood_statistics(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    classes: list[str],
    val_embeddings: np.ndarray | None = None,
    percentile: float = 5.0,
) -> dict[str, Any]:
    """Compute class centroids (supports 1D single-label or 2D multi-hot labels) and OOD threshold."""
    centroids: dict[str, list[float]] = {}
    centroid_matrix_list: list[np.ndarray] = []

    is_multilabel = train_labels.ndim == 2
    for idx, cls_name in enumerate(classes):
        mask = (train_labels[:, idx] >= 0.5) if is_multilabel else (train_labels == idx)
        cls_emb = train_embeddings[mask]
        if len(cls_emb) == 0:
            continue
        centroid = cls_emb.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-8:
            centroid = centroid / norm
        centroids[cls_name] = centroid.astype(np.float32).tolist()
        centroid_matrix_list.append(centroid)

    global_centroid = train_embeddings.mean(axis=0)
    g_norm = float(np.linalg.norm(global_centroid))
    if g_norm > 1e-8:
        global_centroid = global_centroid / g_norm

    centroid_matrix = np.stack(centroid_matrix_list, axis=0)
    ref_emb = val_embeddings if (val_embeddings is not None and len(val_embeddings) >= 5) else train_embeddings
    max_sims = (ref_emb @ centroid_matrix.T).max(axis=1)
    median_sim = float(np.median(max_sims))
    calibrated = float(np.percentile(max_sims, percentile)) - 0.06
    # Ensure threshold never sits above the in-distribution median similarity
    upper_bound = max(0.25, min(0.70, median_sim - 0.05))
    threshold = float(np.clip(calibrated, 0.22, upper_bound))

    return {
        "centroids": centroids,
        "global_centroid": global_centroid.astype(np.float32).tolist(),
        "cosine_threshold": round(threshold, 4),
        "ref_similarity_min": round(float(max_sims.min()), 4),
        "ref_similarity_median": round(float(np.median(max_sims)), 4),
    }


def score_ood_cosine_similarity(
    embedding: np.ndarray,
    ood_stats: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Compute max cosine similarity between a query embedding and known class centroids."""
    if not ood_stats or not ood_stats.get("centroids"):
        return None, None
    emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(emb))
    if norm > 1e-8:
        emb = emb / norm
    centroids = np.asarray(list(ood_stats["centroids"].values()), dtype=np.float32)
    max_sim = float((centroids @ emb).max())
    threshold = float(ood_stats.get("cosine_threshold", 0.50))
    return max_sim, threshold


def check_floral_visual_signal(img: Image.Image) -> tuple[bool, str, dict[str, float]]:
    """Lightweight domain sanity check to flag obvious non-flower images (blank screens, text, solid blocks).

    Explicitly preserves legitimate white/pale Kalanchoe blossoms by checking natural texture
    variance and foliage/floral color presence rather than rejecting low-saturation flowers.
    """
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    rgb.thumbnail((224, 224))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Spatial texture (local gradient energy) — rejects flat graphics/solid colors
    gx = np.abs(np.diff(arr, axis=1)).mean()
    gy = np.abs(np.diff(arr, axis=0)).mean()
    edge_energy = float(gx + gy)
    pixel_std = float(arr.std())

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    val = cmax

    hue = np.zeros_like(cmax)
    mask_d = delta > 1e-6
    mask_r = mask_d & (cmax == r)
    mask_g = mask_d & (cmax == g)
    mask_b = mask_d & (cmax == b)
    hue[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    hue[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    hue[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)

    # Plant foliage green OR warm/pink/red/yellow petals OR bright natural white petals
    foliage_frac = float(((sat >= 0.14) & (val >= 0.12) & (hue >= 62.0) & (hue <= 170.0)).mean())
    warm_floral_frac = float(
        ((sat >= 0.22) & (val >= 0.22) & ((hue < 68.0) | (hue >= 275.0))).mean()
    )
    blue_dominant_frac = float(((sat >= 0.28) & (hue >= 185.0) & (hue <= 260.0)).mean())
    bright_white_frac = float(((sat < 0.18) & (val > 0.72)).mean())

    stats = {
        "edge_energy": round(edge_energy, 4),
        "pixel_std": round(pixel_std, 4),
        "foliage_fraction": round(foliage_frac, 4),
        "warm_floral_fraction": round(warm_floral_frac, 4),
        "blue_dominant_fraction": round(blue_dominant_frac, 4),
        "bright_white_fraction": round(bright_white_frac, 4),
    }

    if pixel_std < 0.035 or edge_energy < 0.015:
        return (
            False,
            "Image lacks natural photographic texture (appears uniform, blank, or synthetic).",
            stats,
        )

    # Reject predominantly blue/cyan scenes with almost no foliage or floral tones
    if blue_dominant_frac > 0.45 and warm_floral_frac < 0.03 and foliage_frac < 0.05:
        return (
            False,
            "Dominant blue/non-botanical color distribution does not match supported Kalanchoe categories.",
            stats,
        )

    # Require at least minimal botanical signal (either warm/pink petals, foliage, or white petals with foliage)
    has_botanical_signal = (
        warm_floral_frac >= 0.025
        or foliage_frac >= 0.05
        or (bright_white_frac >= 0.15 and edge_energy >= 0.04)
    )
    if not has_botanical_signal:
        return (
            False,
            "Insufficient floral or botanical visual evidence for Kalanchoe blossfeldiana.",
            stats,
        )

    return True, "", stats


def normalized_shannon_entropy(probs: np.ndarray) -> float:
    """Compute Shannon entropy normalized to [0, 1] where 1 = uniform uncertainty."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    k = len(p)
    if k <= 1:
        return 0.0
    entropy = -float(np.sum(p * np.log(p)))
    return float(entropy / np.log(k))
