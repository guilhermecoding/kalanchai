"""Scientifically Safe, Calibration-Aware Optical Preprocessing Pipeline for KalanchAI.

Applies controlled, reversible optical corrections while strictly preserving biological flower colors:
  1. Aspect-ratio-preserving resize
  2. Calibrated Brown-Conrady radial lens undistortion (when camera intrinsics are calibrated)
  3. Calibrated or conservative neutral-pixel white balance / regularized 3x3 color matrix
  4. Calibrated 3x3 flat-field illumination uniformity normalization
  5. Controlled exposure / brightness gamma stabilization
  6. Noise-gated edge-preserving mild denoising
  7. Gentle contrast lift & noise-gated controlled sharpness enhancement
  8. Automatic CIELAB petal color-fidelity guard + multi-color-space (RGB/HSV/Lab) telemetry
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy import ndimage

from kalanchoe_ai.optical.calibration import (
    apply_illumination_flatfield,
    apply_radial_undistortion,
    measure_illumination_uniformity,
)
from kalanchoe_ai.segmentation import _rgb_to_lab_pixelwise, segment_flower_roi


@dataclass
class OpticalPreprocessConfig:
    """User- and system-configurable conservative optical preprocessing controls."""

    resize_max_side: int = 1024
    lens_undistort: bool = True
    white_balance: bool = True
    illumination_norm: bool = True
    brightness_norm: bool = True
    contrast_enhance: bool = True
    denoise: bool = True
    sharpen_enhance: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "resize_max_side": self.resize_max_side,
            "lens_undistort": self.lens_undistort,
            "white_balance": self.white_balance,
            "illumination_norm": self.illumination_norm,
            "brightness_norm": self.brightness_norm,
            "contrast_enhance": self.contrast_enhance,
            "denoise": self.denoise,
            "sharpen_enhance": self.sharpen_enhance,
        }


@dataclass
class OpticalPreprocessResult:
    """Processed image alongside exact operation log, CIELAB color-fidelity, and RGB/HSV/Lab telemetry."""

    processed_image: Image.Image
    original_dimensions: tuple[int, int]
    processed_dimensions: tuple[int, int]
    operations_log: list[dict[str, Any]]
    color_fidelity: dict[str, Any]
    color_space_summary: dict[str, Any] | None = None
    calibration_applied: dict[str, Any] | None = None


def _estimate_noise_sigma(arr_rgb_01: np.ndarray) -> float:
    """Fast Immerkaer-style 2D Laplacian noise estimator (returns noise std in 0-255 scale)."""
    gray = (0.299 * arr_rgb_01[:, :, 0] + 0.587 * arr_rgb_01[:, :, 1] + 0.114 * arr_rgb_01[:, :, 2]) * 255.0
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    conv = ndimage.convolve(gray, kernel, mode="reflect")
    h, w = gray.shape
    if h < 4 or w < 4:
        return 0.0
    sigma = float(np.sum(np.abs(conv)) * math.sqrt(0.5 * math.pi) / (6.0 * (w - 2) * (h - 2)))
    return round(sigma, 2)


def _petal_color_spaces(img: Image.Image) -> dict[str, Any]:
    """Measure median RGB, HSV, and CIELAB strictly inside the segmented floral ROI."""
    seg = segment_flower_roi(img, work_size=192)
    crop = seg.isolated_image if seg.flower_detected else img
    small = crop.copy()
    small.thumbnail((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    neutral = np.array([124.0, 116.0, 104.0], dtype=np.float32) / 255.0
    fg = np.linalg.norm(arr - neutral[None, None, :], axis=-1) > 0.06
    if int(fg.sum()) < 25:
        fg = np.ones(arr.shape[:2], dtype=bool)

    fg_rgb = arr[fg]
    med_rgb = [round(float(np.median(fg_rgb[:, c]) * 255.0), 1) for c in range(3)]

    r, g, b = fg_rgb[:, 0], fg_rgb[:, 1], fg_rgb[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    hue = np.zeros_like(cmax)
    nz = delta > 1e-5
    r_m = nz & (cmax == r)
    g_m = nz & (cmax == g) & (~r_m)
    b_m = nz & (~r_m) & (~g_m)
    hue[r_m] = (60.0 * (((g[r_m] - b[r_m]) / delta[r_m]) % 6.0))
    hue[g_m] = (60.0 * (((b[g_m] - r[g_m]) / delta[g_m]) + 2.0))
    hue[b_m] = (60.0 * (((r[b_m] - g[b_m]) / delta[b_m]) + 4.0))
    med_hsv = [
        round(float(np.median(hue)), 1),
        round(float(np.median(sat) * 100.0), 1),
        round(float(np.median(cmax) * 100.0), 1),
    ]

    l_a, a_a, b_a, c_a = _rgb_to_lab_pixelwise(arr)
    med_lab = [
        round(float(np.median(l_a[fg])), 2),
        round(float(np.median(a_a[fg])), 2),
        round(float(np.median(b_a[fg])), 2),
        round(float(np.median(c_a[fg])), 2),
    ]
    return {
        "flower_roi_used": bool(seg.flower_detected),
        "median_rgb": med_rgb,
        "median_hsv_deg_pct": med_hsv,
        "median_cielab_LabC": med_lab,
    }


def verify_optical_color_fidelity(
    orig_img: Image.Image,
    proc_img: Image.Image,
    calibrated_color_used: bool = False,
) -> dict[str, Any]:
    """Verify preprocessing did NOT distort flower chromaticity in CIELAB space."""
    orig_cs = _petal_color_spaces(orig_img)
    proc_cs = _petal_color_spaces(proc_img)
    orig_lab = orig_cs["median_cielab_LabC"]
    proc_lab = proc_cs["median_cielab_LabC"]
    delta_ab = float(math.hypot(float(proc_lab[1] - orig_lab[1]), float(proc_lab[2] - orig_lab[2])))
    delta_l = float(abs(proc_lab[0] - orig_lab[0]))
    is_low_chroma_white = float(orig_lab[3]) <= 15.0 and float(orig_lab[0]) >= 62.0
    # When an explicitly validated neutral-card or color-chart calibration is active, allow it
    # to correct strong ambient color temperature casts (gains are already clamped in calibration.py).
    if calibrated_color_used:
        max_delta_ab = 22.0
    else:
        max_delta_ab = 5.5 if is_low_chroma_white else 9.0
    preserved = delta_ab <= max_delta_ab
    return {
        "color_preserved": preserved,
        "delta_ab": round(delta_ab, 2),
        "delta_L": round(delta_l, 2),
        "max_allowed_delta_ab": max_delta_ab,
        "orig_petal_lab": orig_lab,
        "proc_petal_lab": proc_lab,
    }


def preprocess_optical_image(
    img: Image.Image,
    cfg: OpticalPreprocessConfig | None = None,
    calibration_profile: dict[str, Any] | None = None,
) -> OpticalPreprocessResult:
    """Apply conservative, reversible, calibration-aware optical preprocessing with full audit log."""
    conf = cfg or OpticalPreprocessConfig()
    rgb_orig = ImageOps.exif_transpose(img).convert("RGB")
    orig_dims = rgb_orig.size
    ops: list[dict[str, Any]] = []
    cal_summary = {
        "camera_id": (calibration_profile or {}).get("camera_id", "none"),
        "overall_status": (calibration_profile or {}).get("overall_status", "uncalibrated"),
        "intrinsics_applied": False,
        "white_balance_applied": False,
        "illumination_applied": False,
    }

    work = rgb_orig.copy()

    # 1. Aspect-ratio-preserving resize
    max_side = max(256, int(conf.resize_max_side))
    if max(work.size) > max_side:
        work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        ops.append({"step": "aspect_preserving_resize", "applied": True, "detail": f"{orig_dims[0]}x{orig_dims[1]} -> {work.size[0]}x{work.size[1]}"})
    else:
        ops.append({"step": "aspect_preserving_resize", "applied": False, "detail": f"Preserved native {work.size[0]}x{work.size[1]}"})

    resized_baseline = work.copy()
    arr = np.asarray(work, dtype=np.float32) / 255.0

    # 2. Lens Distortion Correction (only when camera intrinsics are calibrated)
    if conf.lens_undistort:
        cam_cal = (calibration_profile or {}).get("camera_intrinsics", {})
        rad = cam_cal.get("radial_distortion", {})
        if cam_cal.get("calibrated") and (abs(float(rad.get("k1", 0.0))) >= 1e-4 or abs(float(rad.get("k2", 0.0))) >= 1e-4):
            arr = apply_radial_undistortion(arr, rad)
            cal_summary["intrinsics_applied"] = True
            ops.append({
                "step": "lens_distortion_correction",
                "applied": True,
                "detail": f"Calibrated radial undistortion k1={rad.get('k1', 0.0)}, k2={rad.get('k2', 0.0)}",
            })
        else:
            ops.append({"step": "lens_distortion_correction", "applied": False, "detail": "Skipped (no calibrated radial distortion parameters)"})

    # 3. White Balance & Color Calibration (calibrated card/chart takes precedence over heuristic)
    calibrated_color_used = False
    if conf.white_balance:
        wb_cal = (calibration_profile or {}).get("white_balance_color", {})
        if wb_cal.get("calibrated") and wb_cal.get("method") == "color_chart":
            mat = np.asarray(wb_cal.get("color_matrix_3x3"), dtype=np.float32)
            if mat.shape == (3, 3):
                arr = np.clip(np.einsum("hwc,cd->hwd", arr, mat), 0.0, 1.0)
                calibrated_color_used = True
                cal_summary["white_balance_applied"] = True
                ops.append({"step": "calibrated_color_correction", "applied": True, "detail": "Applied validated 6-patch regularized 3x3 color matrix"})
        elif wb_cal.get("calibrated") and wb_cal.get("method") == "neutral_card":
            gains = np.clip(np.asarray(wb_cal.get("rgb_gains", [1.0, 1.0, 1.0]), dtype=np.float32), 0.82, 1.18)
            arr = np.clip(arr * gains[None, None, :], 0.0, 1.0)
            calibrated_color_used = True
            cal_summary["white_balance_applied"] = True
            ops.append({
                "step": "calibrated_white_balance",
                "applied": True,
                "detail": f"Neutral-card calibrated gains R={gains[0]:.3f}, G={gains[1]:.3f}, B={gains[2]:.3f}",
            })
        else:
            cmax = arr.max(axis=2)
            cmin = arr.min(axis=2)
            sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
            neutral_px = (sat <= 0.14) & (cmax >= 0.25) & (cmax <= 0.94)
            if float(neutral_px.mean()) >= 0.04:
                means = arr[neutral_px].mean(axis=0)
                target = float(means.mean())
                raw_gains = target / np.maximum(means, 1e-4)
                gains = np.clip(1.0 + 0.22 * (raw_gains - 1.0), 0.94, 1.06)
                if float(np.max(np.abs(gains - 1.0))) >= 0.008:
                    arr = np.clip(arr * gains[None, None, :], 0.0, 1.0)
                    ops.append({
                        "step": "conservative_white_balance",
                        "applied": True,
                        "detail": f"Neutral-region gains R={gains[0]:.3f}, G={gains[1]:.3f}, B={gains[2]:.3f}",
                    })
                else:
                    ops.append({"step": "conservative_white_balance", "applied": False, "detail": "Neutral balance already within tolerance"})
            else:
                ops.append({"step": "conservative_white_balance", "applied": False, "detail": "Skipped (no neutral reference surface — protecting true flower color)"})

    # 4. Illumination Uniformity Normalization (calibrated 3x3 flat-field when available)
    if conf.illumination_norm:
        ill_cal = (calibration_profile or {}).get("illumination", {})
        if ill_cal.get("calibrated") and ill_cal.get("flat_field_gain_grid_3x3"):
            arr = apply_illumination_flatfield(arr, ill_cal["flat_field_gain_grid_3x3"])
            cal_summary["illumination_applied"] = True
            ops.append({"step": "illumination_normalization", "applied": True, "detail": "Applied calibrated 3x3 flat-field luminance profile"})
        else:
            u_info = measure_illumination_uniformity(arr)
            if u_info["uniformity_score"] < 0.55 and u_info["mean_luminance"] > 0.18:
                grid = np.asarray(u_info["grid_luminance_3x3"], dtype=np.float32)
                raw_g = float(grid.mean()) / np.maximum(grid, 0.08)
                gentle_g = np.clip(1.0 + 0.25 * (raw_g - 1.0), 0.92, 1.08)
                arr = apply_illumination_flatfield(arr, gentle_g.tolist())
                ops.append({
                    "step": "illumination_normalization",
                    "applied": True,
                    "detail": f"Gentle spatial leveling (uniformity={u_info['uniformity_score']:.2f})",
                })
            else:
                ops.append({
                    "step": "illumination_normalization",
                    "applied": False,
                    "detail": f"Uniformity acceptable ({u_info['uniformity_score']:.2f})",
                })

    # 5. Controlled exposure / brightness gamma normalization
    if conf.brightness_norm:
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mean_lum = float(lum.mean())
        gamma = 1.0
        if mean_lum < 0.34:
            gamma = max(0.86, 0.86 + (mean_lum / 0.34) * 0.12)
        elif mean_lum > 0.78:
            gamma = min(1.12, 1.0 + ((mean_lum - 0.78) / 0.22) * 0.12)
        if abs(gamma - 1.0) >= 0.015:
            arr = np.clip(np.power(np.maximum(arr, 1e-6), gamma), 0.0, 1.0)
            ops.append({"step": "controlled_brightness_gamma", "applied": True, "detail": f"gamma={gamma:.3f} (mean_lum={mean_lum:.2f})"})
        else:
            ops.append({"step": "controlled_brightness_gamma", "applied": False, "detail": f"Exposure balanced (mean_lum={mean_lum:.2f})"})

    # 6. Mild noise-gated denoising
    noise_sigma = _estimate_noise_sigma(arr)
    if conf.denoise:
        if noise_sigma >= 7.5:
            cur_im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
            smooth_im = cur_im.filter(ImageFilter.GaussianBlur(radius=0.55))
            s_arr = np.asarray(smooth_im, dtype=np.float32) / 255.0
            arr = np.clip(0.72 * arr + 0.28 * s_arr, 0.0, 1.0)
            ops.append({"step": "mild_noise_reduction", "applied": True, "detail": f"Detected noise sigma={noise_sigma:.1f} -> gentle edge-preserving blend"})
        else:
            ops.append({"step": "mild_noise_reduction", "applied": False, "detail": f"Clean sensor signal (sigma={noise_sigma:.1f})"})

    proc_img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    # 7. Gentle contrast enhancement
    if conf.contrast_enhance:
        lum_std = float((0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).std())
        if lum_std < 0.16:
            factor = 1.08
            proc_img = ImageEnhance.Contrast(proc_img).enhance(factor)
            ops.append({"step": "gentle_contrast_enhancement", "applied": True, "detail": f"Low contrast (std={lum_std:.2f}) -> contrast x{factor:.2f}"})
        else:
            ops.append({"step": "gentle_contrast_enhancement", "applied": False, "detail": f"Contrast already healthy (std={lum_std:.2f})"})

    # 8. Noise-gated controlled sharpness enhancement (only when mildly soft AND low sensor noise)
    if conf.sharpen_enhance:
        gray255 = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) * 255.0
        lap_var = float(np.var(ndimage.laplace(gray255)))
        if 15.0 <= lap_var < 65.0 and noise_sigma < 6.0:
            proc_img = proc_img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=4))
            ops.append({"step": "controlled_sharpness_enhancement", "applied": True, "detail": f"Soft focus (lap_var={lap_var:.1f}) -> mild unsharp mask"})
        else:
            ops.append({"step": "controlled_sharpness_enhancement", "applied": False, "detail": f"Sharpness preserved (lap_var={lap_var:.1f})"})

    # 9. Automatic CIELAB petal color-fidelity guard
    fidelity = verify_optical_color_fidelity(resized_baseline, proc_img, calibrated_color_used=calibrated_color_used)
    if not fidelity["color_preserved"]:
        proc_img = resized_baseline
        ops.append({
            "step": "color_fidelity_guard",
            "applied": True,
            "detail": f"Reverted color/lighting adjustments to protect true flower color (delta_ab={fidelity['delta_ab']} > {fidelity['max_allowed_delta_ab']})",
        })
        fidelity = verify_optical_color_fidelity(resized_baseline, proc_img, calibrated_color_used=False)

    cs_summary = _petal_color_spaces(proc_img)
    return OpticalPreprocessResult(
        processed_image=proc_img,
        original_dimensions=orig_dims,
        processed_dimensions=proc_img.size,
        operations_log=ops,
        color_fidelity=fidelity,
        color_space_summary=cs_summary,
        calibration_applied=cal_summary,
    )
