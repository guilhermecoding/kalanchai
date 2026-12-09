"""Objective Optical Image Quality Assessment for KalanchAI.

Measures real, computable image-processing quality indicators (ZERO fabricated physical or
spectrometric measurements):
- Sharpness / Blur detection (2D Laplacian variance + Sobel edge energy)
- Illumination & Exposure (mean luminance, underexposed & overexposed pixel fractions)
- Illumination uniformity & specular reflection hotspots (3x3 spatial luminance grid)
- Resolution adequacy
- Sensor noise estimation (Immerkaer Laplacian sigma)
- Flower visibility check (reusing `segment_flower_roi`)
- Color cast / neutral channel distortion check

Outputs a transparent 3-tier status (while always allowing informed user override):
- "suitable": Image approved for analysis
- "suitable_with_limitations": Image accepted with warnings
- "insufficient": Image requires recapture
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from kalanchoe_ai.optical.calibration import measure_illumination_uniformity
from kalanchoe_ai.optical.preprocessing import _estimate_noise_sigma
from kalanchoe_ai.segmentation import segment_flower_roi


def assess_optical_quality(img: Image.Image) -> dict[str, Any]:
    """Compute real optical image quality indicators and actionable capture recommendations."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = rgb.size
    min_side = min(orig_w, orig_h)
    megapixels = round((orig_w * orig_h) / 1e6, 2)

    work = rgb.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 1. Sharpness / Blur detection
    lap = ndimage.laplace(gray * 255.0)
    laplacian_var = float(np.var(lap))
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    edge_energy = float(np.mean(np.hypot(gx, gy)))

    # 2. Illumination, Exposure, Uniformity & Reflections
    ill = measure_illumination_uniformity(arr)
    mean_lum = float(ill["mean_luminance"])
    lum_std = float(gray.std())
    underexposed_ratio = float(ill["underexposed_pct"]) / 100.0
    overexposed_ratio = float(ill["overexposed_pct"]) / 100.0
    uniformity_score = float(ill["uniformity_score"])
    reflection_pct = float(ill["reflection_hotspot_pct"])

    # 3. Noise estimation
    noise_sigma = _estimate_noise_sigma(arr)

    # 4. Color cast distortion on bright/neutral pixels
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    neutral_px = (sat <= 0.18) & (cmax >= 0.25) & (cmax <= 0.95)
    if float(neutral_px.mean()) >= 0.04:
        n_means = arr[neutral_px].mean(axis=0)
        color_cast_index = float(np.max(n_means) - np.min(n_means))
    else:
        color_cast_index = 0.0

    # 5. Flower visibility (reusing KalanchAI's Flower-First segmentation!)
    seg = segment_flower_roi(rgb)

    issues: list[dict[str, str]] = []
    recommendations: list[str] = []
    penalty = 0

    # Resolution checks
    if min_side < 160:
        issues.append({"code": "very_low_resolution", "severity": "high", "message": f"Very low resolution ({orig_w}x{orig_h}px)."})
        recommendations.append("Capture a sharper photo closer to the plant (recommended >= 480px).")
        penalty += 40
    elif min_side < 320:
        issues.append({"code": "low_resolution", "severity": "medium", "message": f"Moderate/low resolution ({orig_w}x{orig_h}px)."})
        recommendations.append("Use a higher-resolution capture for finer petal detail.")
        penalty += 15

    # Blur / Sharpness checks
    if laplacian_var < 22.0 and edge_energy < 0.055:
        issues.append({"code": "excessive_blur", "severity": "high", "message": f"Excessive blur / out of focus (sharpness={laplacian_var:.1f})."})
        recommendations.append("Hold the camera steady and tap to focus directly on the flower cluster.")
        penalty += 40
    elif laplacian_var < 55.0 and edge_energy < 0.09:
        issues.append({"code": "mild_blur", "severity": "medium", "message": f"Slight softness detected (sharpness={laplacian_var:.1f})."})
        recommendations.append("Refocus on the petals if fine individual flower counting is needed.")
        penalty += 15

    # Exposure & Illumination checks
    if mean_lum < 0.16 or underexposed_ratio > 0.55:
        issues.append({"code": "underexposure", "severity": "high", "message": f"Severe underexposure / poor illumination (luminance={mean_lum:.2f})."})
        recommendations.append("Move the plant to brighter diffuse daylight or enable soft front lighting.")
        penalty += 35
    elif mean_lum < 0.25 or underexposed_ratio > 0.35:
        issues.append({"code": "dim_lighting", "severity": "medium", "message": f"Dim illumination or strong shadows (luminance={mean_lum:.2f})."})
        recommendations.append("Add diffuse lighting to prevent red/pink shadow shifts.")
        penalty += 15

    if mean_lum > 0.88 or overexposed_ratio > 0.48:
        issues.append({"code": "overexposure", "severity": "high", "message": f"Severe overexposure / blown highlights ({overexposed_ratio*100:.0f}% clipped)."})
        recommendations.append("Avoid harsh direct sunlight or reduce camera exposure to preserve petal colors.")
        penalty += 35
    elif overexposed_ratio > 0.28:
        issues.append({"code": "bright_highlights", "severity": "medium", "message": f"Strong bright highlights detected ({overexposed_ratio*100:.0f}% clipped)."})
        recommendations.append("Diffuse direct sunlight so white or pastel petals do not wash out.")
        penalty += 12

    # Illumination uniformity & specular reflections
    if uniformity_score < 0.48:
        issues.append({"code": "uneven_illumination", "severity": "medium", "message": f"Uneven illumination / strong lighting gradient (uniformity={uniformity_score:.2f})."})
        recommendations.append("Use even diffuse lighting or run Illumination Calibration for your camera.")
        penalty += 12
    if reflection_pct > 28.0:
        issues.append({"code": "excessive_reflections", "severity": "medium", "message": f"Strong specular reflections detected ({reflection_pct:.1f}% of frame)."})
        recommendations.append("Tilt the camera slightly or diffuse light to avoid glossy glare on leaves and petals.")
        penalty += 10

    # Noise checks
    if noise_sigma > 16.0:
        issues.append({"code": "excessive_noise", "severity": "medium", "message": f"Elevated sensor noise (sigma={noise_sigma:.1f})."})
        recommendations.append("Use better lighting to lower camera ISO noise.")
        penalty += 18

    # Color cast check
    if color_cast_index > 0.14:
        issues.append({"code": "color_cast", "severity": "medium", "message": f"Noticeable lighting color cast detected (index={color_cast_index:.2f})."})
        recommendations.append("Capture under neutral daylight or calibrate White Balance with a neutral card.")
        penalty += 12

    # Flower visibility check
    if not seg.flower_detected:
        issues.append({"code": "incomplete_flower_visibility", "severity": "high", "message": "No clear Kalanchoe flower region isolated."})
        recommendations.append("Center the flowering crown of the Kalanchoe plant clearly in the frame.")
        penalty += 45
    elif seg.flower_area_ratio < 0.035:
        issues.append({"code": "small_flower_area", "severity": "medium", "message": f"Flowers occupy a small portion of the frame ({seg.flower_area_ratio*100:.1f}%)."})
        recommendations.append("Move slightly closer so flower petals fill more of the optical frame.")
        penalty += 15

    score_pct = max(0, min(100, 100 - penalty))
    has_high = any(i["severity"] == "high" for i in issues)

    if score_pct >= 75 and not has_high:
        status = "suitable"
        status_label = "Image approved for analysis"
    elif score_pct >= 45 and len([i for i in issues if i["severity"] == "high"]) <= 1:
        status = "suitable_with_limitations"
        status_label = "Image accepted with warnings"
    else:
        status = "insufficient"
        status_label = "Image requires recapture"

    if not recommendations:
        recommendations.append("Image meets KalanchAI optical quality guidelines. Ready to forward to AI analysis.")

    return {
        "status": status,
        "status_label": status_label,
        "score_pct": int(score_pct),
        "can_proceed": True,
        "metrics": {
            "width": int(orig_w),
            "height": int(orig_h),
            "megapixels": megapixels,
            "sharpness_laplacian_var": round(laplacian_var, 1),
            "edge_energy": round(edge_energy, 4),
            "mean_luminance": round(mean_lum, 3),
            "contrast_std": round(lum_std, 3),
            "illumination_uniformity": round(uniformity_score, 3),
            "reflection_hotspot_pct": round(reflection_pct, 1),
            "underexposed_pct": round(underexposed_ratio * 100.0, 1),
            "overexposed_pct": round(overexposed_ratio * 100.0, 1),
            "noise_sigma": noise_sigma,
            "color_cast_index": round(color_cast_index, 3),
            "flower_visible": bool(seg.flower_detected),
            "flower_coverage_pct": round(seg.flower_area_ratio * 100.0, 1),
        },
        "issues": issues,
        "recommendations": recommendations,
    }
