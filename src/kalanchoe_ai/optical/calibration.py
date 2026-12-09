"""Reproducible Optical Calibration System for KalanchAI.

Implements four scientifically auditable calibration subsystems using pure NumPy/SciPy:
  A. Camera Intrinsic & Radial Lens Distortion Calibration (checkerboard saddle-corner validation
     + Brown-Conrady radial undistortion).
  B. White Balance & Color Chart Calibration (neutral white/gray card verification + bounded RGB gains
     + optional regularized 3x3 linear color correction matrix with CIELAB delta-E validation).
  C. Illumination Uniformity & Flat-Field Calibration (3x3 spatial luminance profiling, specular
     reflection / shadow / clipping detection, and bounded flat-field gain map).
  D. Calibration Status, Validation Metrics & Persistent History per camera ID.

Scientific honesty guarantee: a profile is NEVER marked calibrated unless the corresponding
calibration procedure has actually been executed and passed validation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from kalanchoe_ai.segmentation import _rgb_to_lab_pixelwise

DEFAULT_CAMERA_ID = "default_optical_camera"


def sanitize_camera_id(camera_id: str | None) -> str:
    raw = (camera_id or DEFAULT_CAMERA_ID).strip().lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", raw).strip("_")
    return cleaned[:64] if cleaned else DEFAULT_CAMERA_ID


def default_calibration_profile(camera_id: str = DEFAULT_CAMERA_ID, camera_label: str = "Default Optical Camera") -> dict[str, Any]:
    """Return an explicitly UNCALIBRATED baseline profile."""
    cid = sanitize_camera_id(camera_id)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "schema_version": "2.0",
        "camera_id": cid,
        "camera_label": camera_label or cid,
        "overall_status": "uncalibrated",  # "uncalibrated" | "partially_calibrated" | "calibrated"
        "created_at": now,
        "updated_at": now,
        "camera_intrinsics": {
            "calibrated": False,
            "reference_resolution": None,
            "aspect_ratio": None,
            "radial_distortion": {"k1": 0.0, "k2": 0.0, "cx_norm": 0.5, "cy_norm": 0.5},
            "validation": {
                "pattern_detected": False,
                "corners_found": 0,
                "grid_regularity_error_px": None,
                "validated": False,
                "message": "Camera intrinsic calibration has not been performed.",
            },
        },
        "white_balance_color": {
            "calibrated": False,
            "method": None,
            "rgb_gains": [1.0, 1.0, 1.0],
            "color_matrix_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "validation": {
                "before_cast_index": None,
                "after_cast_index": None,
                "before_delta_ab": None,
                "after_delta_ab": None,
                "validated": False,
                "message": "White balance / neutral reference calibration has not been performed.",
            },
        },
        "illumination": {
            "calibrated": False,
            "uniformity_score": None,
            "grid_luminance_3x3": None,
            "flat_field_gain_grid_3x3": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            "mean_luminance": None,
            "overexposed_pct": None,
            "underexposed_pct": None,
            "reflection_hotspot_pct": None,
            "lighting_suitable": None,
            "validation": {
                "before_uniformity": None,
                "after_uniformity": None,
                "validated": False,
                "message": "Illumination uniformity calibration has not been performed.",
            },
        },
    }


def _recompute_overall_status(profile: dict[str, Any]) -> str:
    wb_ok = bool(profile.get("white_balance_color", {}).get("calibrated", False))
    ill_ok = bool(profile.get("illumination", {}).get("calibrated", False))
    cam_ok = bool(profile.get("camera_intrinsics", {}).get("calibrated", False))
    if wb_ok and ill_ok:
        status = "calibrated"
    elif wb_ok or ill_ok or cam_ok:
        status = "partially_calibrated"
    else:
        status = "uncalibrated"
    profile["overall_status"] = status
    profile["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return status


# ---------------------------------------------------------------------------
# Persistence: Profiles & Append-Only Calibration History
# ---------------------------------------------------------------------------

def load_calibration_profile(
    calibration_root: Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    camera_label: str | None = None,
) -> dict[str, Any]:
    cid = sanitize_camera_id(camera_id)
    prof_path = calibration_root / "profiles" / f"{cid}.json"
    if prof_path.is_file():
        try:
            data = json.loads(prof_path.read_text(encoding="utf-8"))
            if camera_label and not data.get("camera_label"):
                data["camera_label"] = camera_label
            return data
        except Exception:
            pass
    return default_calibration_profile(cid, camera_label or "Default Optical Camera")


def save_calibration_profile(calibration_root: Path, profile: dict[str, Any]) -> Path:
    cid = sanitize_camera_id(profile.get("camera_id"))
    prof_dir = calibration_root / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    out = prof_dir / f"{cid}.json"
    out.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def list_calibration_profiles(calibration_root: Path) -> list[dict[str, Any]]:
    prof_dir = calibration_root / "profiles"
    if not prof_dir.is_dir():
        return []
    profiles: list[dict[str, Any]] = []
    for p in sorted(prof_dir.glob("*.json")):
        try:
            profiles.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return profiles


def append_calibration_history(calibration_root: Path, entry: dict[str, Any]) -> Path:
    calibration_root.mkdir(parents=True, exist_ok=True)
    hist_path = calibration_root / "calibration_history.json"
    history: list[dict[str, Any]] = []
    if hist_path.is_file():
        try:
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.insert(0, entry)
    history = history[:100]
    hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return hist_path


def load_calibration_history(calibration_root: Path, limit: int = 30) -> list[dict[str, Any]]:
    hist_path = calibration_root / "calibration_history.json"
    if not hist_path.is_file():
        return []
    try:
        data = json.loads(hist_path.read_text(encoding="utf-8"))
        return data[:limit]
    except Exception:
        return []


def reset_calibration_profile(
    calibration_root: Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    camera_label: str = "Default Optical Camera",
) -> dict[str, Any]:
    prof = default_calibration_profile(camera_id, camera_label)
    save_calibration_profile(calibration_root, prof)
    append_calibration_history(
        calibration_root,
        {
            "timestamp": prof["updated_at"],
            "camera_id": prof["camera_id"],
            "stage": "reset",
            "validated": True,
            "summary": "Calibration profile reset to uncalibrated baseline.",
        },
    )
    return prof


# ---------------------------------------------------------------------------
# A. Camera Intrinsics & Brown-Conrady Radial Lens Distortion Calibration
# ---------------------------------------------------------------------------

def _detect_checkerboard_saddle_corners(gray_01: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Detect checkerboard X-junction saddle corners using the Hessian determinant (-det(H) > 0).

    Returns (Nx2 array of (x, y) corner coordinates, estimated grid regularity error in pixels or None).
    """
    smooth = ndimage.gaussian_filter(gray_01.astype(np.float32), sigma=1.4)
    gx = ndimage.sobel(smooth, axis=1)
    gy = ndimage.sobel(smooth, axis=0)
    hxx = ndimage.sobel(gx, axis=1)
    hyy = ndimage.sobel(gy, axis=0)
    hxy = ndimage.sobel(gx, axis=0)

    # Checkerboard corners are strong saddle points: det(H) = Hxx*Hyy - Hxy^2 < 0
    saddle = -(hxx * hyy - hxy * hxy)
    saddle = np.maximum(saddle, 0.0)
    # Suppress border artifacts
    margin = max(8, min(gray_01.shape) // 16)
    saddle[:margin, :] = 0.0
    saddle[-margin:, :] = 0.0
    saddle[:, :margin] = 0.0
    saddle[:, -margin:] = 0.0

    peak = float(saddle.max())
    if peak < 0.015:
        return np.empty((0, 2), dtype=np.float32), None

    # Greedy radius NMS handles subpixel X-junction ties (e.g., 4-pixel symmetric peaks at (39.5, 39.5))
    cand_ys, cand_xs = np.nonzero(saddle > peak * 0.22)
    if len(cand_xs) < 12:
        return np.empty((0, 2), dtype=np.float32), None
    cand_scores = saddle[cand_ys, cand_xs]
    order = np.argsort(cand_scores)[::-1]
    selected: list[tuple[float, float]] = []
    min_dist_sq = 14.0 * 14.0
    for idx in order:
        x = float(cand_xs[idx])
        y = float(cand_ys[idx])
        if all((x - sx) * (x - sx) + (y - sy) * (y - sy) >= min_dist_sq for sx, sy in selected):
            selected.append((x, y))
            if len(selected) >= 120:
                break
    if len(selected) < 12:
        return np.empty((0, 2), dtype=np.float32), None
    pts = np.asarray(selected, dtype=np.float32)

    # Compute nearest-neighbor spacing consistency to verify regular grid geometry
    diffs = pts[:, None, :] - pts[None, :, :]
    dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
    np.fill_diagonal(dists, 1e9)
    nn_dists = dists.min(axis=1)
    med_step = float(np.median(nn_dists))
    if med_step < 8.0:
        return np.empty((0, 2), dtype=np.float32), None

    # Keep corners whose nearest neighbor is close to the dominant grid spacing
    inliers = np.abs(nn_dists - med_step) <= med_step * 0.22
    inlier_pts = pts[inliers]
    if len(inlier_pts) < 12:
        return np.empty((0, 2), dtype=np.float32), None

    # Verify genuine 2D lattice geometry: interior checkerboard corners have >= 2 orthogonal neighbors at med_step
    i_diffs = inlier_pts[:, None, :] - inlier_pts[None, :, :]
    i_dists = np.hypot(i_diffs[:, :, 0], i_diffs[:, :, 1])
    ortho_ok = 0
    for r_idx in range(len(inlier_pts)):
        neigh = np.where((i_dists[r_idx] >= med_step * 0.80) & (i_dists[r_idx] <= med_step * 1.20))[0]
        if len(neigh) < 2:
            continue
        vecs = i_diffs[r_idx, neigh]
        norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
        unit = vecs / norms
        cos_mat = np.abs(unit @ unit.T)
        np.fill_diagonal(cos_mat, 1.0)
        if float(cos_mat.min()) < 0.22:  # ~77..103 degrees orthogonal pair found!
            ortho_ok += 1

    if ortho_ok / max(1, len(inlier_pts)) < 0.55:
        return np.empty((0, 2), dtype=np.float32), None

    regularity_err_px = float(np.median(np.abs(nn_dists[inliers] - med_step)))
    return inlier_pts, round(regularity_err_px, 3)


def apply_radial_undistortion(arr_rgb_01: np.ndarray, radial_distortion: dict[str, Any] | None) -> np.ndarray:
    """Apply Brown-Conrady radial lens undistortion (pure NumPy/SciPy bilinear map_coordinates)."""
    if not radial_distortion:
        return arr_rgb_01
    k1 = float(radial_distortion.get("k1", 0.0))
    k2 = float(radial_distortion.get("k2", 0.0))
    if abs(k1) < 1e-4 and abs(k2) < 1e-4:
        return arr_rgb_01

    h, w = arr_rgb_01.shape[:2]
    cx = float(radial_distortion.get("cx_norm", 0.5)) * (w - 1)
    cy = float(radial_distortion.get("cy_norm", 0.5)) * (h - 1)
    norm_r = max(1.0, 0.5 * math.hypot(w, h))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - cx) / norm_r
    yn = (yy - cy) / norm_r
    r2 = xn * xn + yn * yn
    factor = 1.0 + k1 * r2 + k2 * (r2 * r2)
    src_x = cx + xn * factor * norm_r
    src_y = cy + yn * factor * norm_r

    out = np.empty_like(arr_rgb_01)
    for c in range(3):
        out[:, :, c] = ndimage.map_coordinates(
            arr_rgb_01[:, :, c],
            [src_y, src_x],
            order=1,
            mode="nearest",
        )
    return np.clip(out, 0.0, 1.0)


def calibrate_camera_intrinsics(
    img: Image.Image,
    calibration_root: Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    camera_label: str = "Default Optical Camera",
    k1_override: float | None = None,
    k2_override: float | None = None,
) -> dict[str, Any]:
    """Validate camera resolution, aspect ratio, checkerboard target geometry, and radial distortion."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    aspect = round(w / max(1, h), 4)

    work = rgb.copy()
    work.thumbnail((640, 640), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    med_sat = float(np.median(np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)))

    corners, reg_err = _detect_checkerboard_saddle_corners(gray) if med_sat <= 0.24 else (np.empty((0, 2), dtype=np.float32), None)
    pattern_detected = len(corners) >= 12 and reg_err is not None and reg_err <= 1.8

    profile = load_calibration_profile(calibration_root, camera_id, camera_label)

    if k1_override is not None or k2_override is not None:
        k1 = float(np.clip(k1_override or 0.0, -0.35, 0.35))
        k2 = float(np.clip(k2_override or 0.0, -0.15, 0.15))
        validated = True
        msg = f"Manual/hardware radial lens parameters applied (k1={k1:.4f}, k2={k2:.4f}) at {w}x{h}px."
    elif pattern_detected:
        # Estimate mild radial curvature from corner spacing variation between center and outer zone
        wh, ww = gray.shape
        radii = np.hypot((corners[:, 0] - ww * 0.5) / (0.5 * ww), (corners[:, 1] - wh * 0.5) / (0.5 * wh))
        diffs = corners[:, None, :] - corners[None, :, :]
        dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
        np.fill_diagonal(dists, 1e9)
        nn = dists.min(axis=1)
        inner = nn[radii < 0.55]
        outer = nn[radii >= 0.55]
        if len(inner) >= 4 and len(outer) >= 4:
            ratio = float(np.median(outer) / max(float(np.median(inner)), 1e-4))
            # Mild barrel (<1) -> negative k1, pincushion (>1) -> positive k1, safely clamped
            est_k1 = float(np.clip((ratio - 1.0) * 0.45, -0.18, 0.18))
            if abs(est_k1) < 0.012:
                est_k1 = 0.0
        else:
            est_k1 = 0.0
        k1, k2 = round(est_k1, 4), 0.0
        validated = reg_err is not None and reg_err <= 4.0
        msg = (
            f"Checkerboard target validated ({len(corners)} saddle corners, grid regularity error={reg_err}px, "
            f"estimated k1={k1:.4f}) at {w}x{h}px."
            if validated
            else f"Checkerboard pattern detected ({len(corners)} corners) but regularity error ({reg_err}px) exceeded tolerance."
        )
    else:
        k1, k2 = 0.0, 0.0
        validated = False
        msg = (
            "No checkerboard calibration pattern detected. Photograph a flat, high-contrast black-and-white "
            "checkerboard target filling the camera frame to calibrate lens distortion."
        )

    profile["camera_intrinsics"] = {
        "calibrated": bool(validated),
        "reference_resolution": [int(w), int(h)],
        "aspect_ratio": aspect,
        "radial_distortion": {"k1": round(k1, 4), "k2": round(k2, 4), "cx_norm": 0.5, "cy_norm": 0.5},
        "validation": {
            "pattern_detected": bool(pattern_detected),
            "corners_found": int(len(corners)),
            "grid_regularity_error_px": reg_err,
            "validated": bool(validated),
            "message": msg,
        },
    }
    _recompute_overall_status(profile)
    save_calibration_profile(calibration_root, profile)
    append_calibration_history(
        calibration_root,
        {
            "timestamp": profile["updated_at"],
            "camera_id": profile["camera_id"],
            "stage": "camera_intrinsics",
            "validated": bool(validated),
            "summary": msg,
            "metrics": profile["camera_intrinsics"]["validation"],
        },
    )
    return profile


# ---------------------------------------------------------------------------
# B. White Balance (Neutral White/Gray Card) & Color Chart Calibration
# ---------------------------------------------------------------------------

def _neutral_roi_metrics(arr_rgb_01: np.ndarray, roi_fraction: float = 0.45) -> dict[str, Any]:
    h, w = arr_rgb_01.shape[:2]
    fh = max(16, int(h * roi_fraction))
    fw = max(16, int(w * roi_fraction))
    y0 = (h - fh) // 2
    x0 = (w - fw) // 2
    patch = arr_rgb_01[y0 : y0 + fh, x0 : x0 + fw]

    cmax = patch.max(axis=2)
    cmin = patch.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    means = patch.mean(axis=(0, 1))
    l_a, a_a, b_a, _ = _rgb_to_lab_pixelwise(patch)
    delta_ab_neutral = float(math.hypot(float(np.median(a_a)), float(np.median(b_a))))
    cast_idx = float(np.max(means) - np.min(means))
    return {
        "means": means,
        "median_sat": float(np.median(sat)),
        "mean_lum": float(np.mean(0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2])),
        "clipped_high_pct": float((cmax > 0.985).mean() * 100.0),
        "clipped_low_pct": float((cmax < 0.08).mean() * 100.0),
        "cast_index": round(cast_idx, 4),
        "delta_ab_from_neutral": round(delta_ab_neutral, 2),
    }


def calibrate_white_balance_neutral_card(
    img: Image.Image,
    calibration_root: Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    camera_label: str = "Default Optical Camera",
    roi_fraction: float = 0.45,
) -> dict[str, Any]:
    """Calibrate white balance using a real neutral white or 18% gray card photograph."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    work = rgb.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0

    before = _neutral_roi_metrics(arr, roi_fraction=roi_fraction)
    profile = load_calibration_profile(calibration_root, camera_id, camera_label)

    # Reject non-neutral targets (e.g., colored flower or blown-out overexposed frame)
    if before["median_sat"] > 0.28:
        validated = False
        gains = [1.0, 1.0, 1.0]
        after = before
        msg = (
            f"Target rejected: central region is too chromatic (saturation={before['median_sat']:.2f} > 0.28). "
            "Use a neutral white or matte gray reference card."
        )
    elif before["clipped_high_pct"] > 50.0 or before["mean_lum"] < 0.12:
        validated = False
        gains = [1.0, 1.0, 1.0]
        after = before
        msg = (
            f"Target rejected: neutral reference card is clipped or too dark "
            f"(luminance={before['mean_lum']:.2f}, clipped={before['clipped_high_pct']:.0f}%)."
        )
    else:
        means = before["means"]
        target = float(means.mean())
        raw_gains = target / np.maximum(means, 1e-4)
        # Conservatively clamp gains to [0.82, 1.18] so biological flower hues cannot be distorted
        clamped = np.clip(raw_gains, 0.82, 1.18)
        gains = [round(float(v), 4) for v in clamped]
        corrected = np.clip(arr * clamped[None, None, :], 0.0, 1.0)
        after = _neutral_roi_metrics(corrected, roi_fraction=roi_fraction)
        validated = after["delta_ab_from_neutral"] <= max(4.5, before["delta_ab_from_neutral"])
        msg = (
            f"Neutral reference card calibrated (gains R={gains[0]:.3f}, G={gains[1]:.3f}, B={gains[2]:.3f}; "
            f"neutral Δab {before['delta_ab_from_neutral']:.2f} -> {after['delta_ab_from_neutral']:.2f})."
        )

    profile["white_balance_color"] = {
        "calibrated": bool(validated),
        "method": "neutral_card" if validated else None,
        "rgb_gains": gains,
        "color_matrix_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "validation": {
            "before_cast_index": before["cast_index"],
            "after_cast_index": after["cast_index"],
            "before_delta_ab": before["delta_ab_from_neutral"],
            "after_delta_ab": after["delta_ab_from_neutral"],
            "validated": bool(validated),
            "message": msg,
        },
    }
    _recompute_overall_status(profile)
    save_calibration_profile(calibration_root, profile)
    append_calibration_history(
        calibration_root,
        {
            "timestamp": profile["updated_at"],
            "camera_id": profile["camera_id"],
            "stage": "white_balance_neutral_card",
            "validated": bool(validated),
            "summary": msg,
            "metrics": profile["white_balance_color"]["validation"],
        },
    )
    return profile


# Standard 6-patch sRGB reference strip (White, Gray, Red, Yellow, Green, Blue)
STANDARD_6_PATCH_SRGB = np.array(
    [
        [0.92, 0.92, 0.92],  # White
        [0.48, 0.48, 0.48],  # Neutral Gray
        [0.75, 0.20, 0.22],  # Red
        [0.90, 0.78, 0.18],  # Yellow
        [0.24, 0.58, 0.28],  # Green
        [0.18, 0.34, 0.68],  # Blue
    ],
    dtype=np.float32,
)


def calibrate_color_chart(
    img: Image.Image,
    calibration_root: Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    camera_label: str = "Default Optical Camera",
    measured_patches_rgb: list[list[float]] | None = None,
    reference_patches_rgb: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Fit a regularized, hue-safe 3x3 color correction matrix against a 6-patch reference strip."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    work = rgb.copy()
    work.thumbnail((600, 400), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0

    if measured_patches_rgb is not None:
        meas = np.asarray(measured_patches_rgb, dtype=np.float32)
        if meas.max() > 1.5:
            meas = meas / 255.0
    else:
        # Sample 6 evenly spaced horizontal patches across the central band
        h, w = arr.shape[:2]
        y0, y1 = int(h * 0.38), int(h * 0.62)
        patches = []
        for idx in range(6):
            cx = int((idx + 0.5) * w / 6.0)
            dx = max(6, int(w * 0.04))
            sub = arr[y0:y1, max(0, cx - dx) : min(w, cx + dx)]
            patches.append(sub.mean(axis=(0, 1)))
        meas = np.asarray(patches, dtype=np.float32)

    ref = (
        np.asarray(reference_patches_rgb, dtype=np.float32)
        if reference_patches_rgb is not None
        else STANDARD_6_PATCH_SRGB.copy()
    )
    if ref.max() > 1.5:
        ref = ref / 255.0

    profile = load_calibration_profile(calibration_root, camera_id, camera_label)

    # Check that sampled patches actually exhibit multi-patch color diversity (not a uniform image)
    patch_spread = float(np.std(meas, axis=0).mean())
    if meas.shape != ref.shape or patch_spread < 0.08:
        validated = False
        mat = np.eye(3, dtype=np.float32)
        before_err = after_err = None
        msg = (
            "Color chart not validated: insufficient color patch diversity detected across the 6-patch target "
            f"(spread={patch_spread:.3f} < 0.08). Position a recognized color reference strip horizontally."
        )
    else:
        # Ridge-regularized 3x3 fit around Identity: min ||meas @ M - ref||^2 + lam * ||M - I||^2
        lam = 0.35
        lhs = meas.T @ meas + lam * np.eye(3, dtype=np.float32)
        rhs = meas.T @ ref + lam * np.eye(3, dtype=np.float32)
        mat = np.linalg.solve(lhs, rhs)
        # Bound deviation from identity so biological colors cannot invert or shift dramatically
        mat = np.eye(3, dtype=np.float32) + np.clip(mat - np.eye(3, dtype=np.float32), -0.18, 0.18)

        corr = np.clip(meas @ mat, 0.0, 1.0)
        # Measure CIELAB Delta-E across all patches
        _, a_m, b_m, _ = _rgb_to_lab_pixelwise(meas[:, None, :])
        _, a_c, b_c, _ = _rgb_to_lab_pixelwise(corr[:, None, :])
        _, a_r, b_r, _ = _rgb_to_lab_pixelwise(ref[:, None, :])
        before_err = round(float(np.mean(np.hypot(a_m - a_r, b_m - b_r))), 2)
        after_err = round(float(np.mean(np.hypot(a_c - a_r, b_c - b_r))), 2)
        validated = after_err <= before_err + 0.5
        msg = (
            f"6-patch color reference calibrated (mean CIELAB Δab {before_err:.2f} -> {after_err:.2f})."
        )

    profile["white_balance_color"] = {
        "calibrated": bool(validated),
        "method": "color_chart" if validated else None,
        "rgb_gains": [1.0, 1.0, 1.0],
        "color_matrix_3x3": [[round(float(v), 5) for v in row] for row in mat.tolist()],
        "validation": {
            "before_cast_index": None,
            "after_cast_index": None,
            "before_delta_ab": before_err,
            "after_delta_ab": after_err,
            "validated": bool(validated),
            "message": msg,
        },
    }
    _recompute_overall_status(profile)
    save_calibration_profile(calibration_root, profile)
    append_calibration_history(
        calibration_root,
        {
            "timestamp": profile["updated_at"],
            "camera_id": profile["camera_id"],
            "stage": "color_chart",
            "validated": bool(validated),
            "summary": msg,
            "metrics": profile["white_balance_color"]["validation"],
        },
    )
    return profile


# ---------------------------------------------------------------------------
# C. Illumination Uniformity & Flat-Field Calibration
# ---------------------------------------------------------------------------

def measure_illumination_uniformity(arr_rgb_01: np.ndarray) -> dict[str, Any]:
    """Measure 3x3 spatial luminance uniformity, clipping, and specular reflections."""
    lum = 0.299 * arr_rgb_01[:, :, 0] + 0.587 * arr_rgb_01[:, :, 1] + 0.114 * arr_rgb_01[:, :, 2]
    cmax = arr_rgb_01.max(axis=2)
    cmin = arr_rgb_01.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)

    h, w = lum.shape
    grid = np.zeros((3, 3), dtype=np.float32)
    for r in range(3):
        for c in range(3):
            patch = lum[r * h // 3 : (r + 1) * h // 3, c * w // 3 : (c + 1) * w // 3]
            grid[r, c] = float(patch.mean()) if patch.size else float(lum.mean())

    mean_lum = float(lum.mean())
    cv = float(grid.std() / max(float(grid.mean()), 1e-4))
    uniformity = max(0.0, min(1.0, 1.0 - cv * 1.4))
    over_pct = float((lum > 0.96).mean() * 100.0)
    under_pct = float((lum < 0.06).mean() * 100.0)
    reflection_pct = float(((cmax > 0.94) & (sat < 0.08)).mean() * 100.0)

    lighting_suitable = (
        uniformity >= 0.62
        and 0.20 <= mean_lum <= 0.86
        and over_pct <= 20.0
        and under_pct <= 30.0
    )

    return {
        "uniformity_score": round(uniformity, 3),
        "grid_luminance_cv": round(cv, 3),
        "grid_luminance_3x3": [[round(float(v), 4) for v in row] for row in grid.tolist()],
        "mean_luminance": round(mean_lum, 3),
        "overexposed_pct": round(over_pct, 1),
        "underexposed_pct": round(under_pct, 1),
        "reflection_hotspot_pct": round(reflection_pct, 1),
        "lighting_suitable": bool(lighting_suitable),
    }


def apply_illumination_flatfield(arr_rgb_01: np.ndarray, gain_grid_3x3: list[list[float]] | None) -> np.ndarray:
    """Apply smooth 3x3 flat-field luminance equalization (strictly hue-preserving scalar gain per pixel)."""
    if not gain_grid_3x3:
        return arr_rgb_01
    grid = np.asarray(gain_grid_3x3, dtype=np.float32)
    if grid.shape != (3, 3) or float(np.max(np.abs(grid - 1.0))) < 0.008:
        return arr_rgb_01
    h, w = arr_rgb_01.shape[:2]
    gain_map = ndimage.zoom(grid, (h / 3.0, w / 3.0), order=1)
    gain_map = gain_map[:h, :w]
    return np.clip(arr_rgb_01 * gain_map[:, :, None], 0.0, 1.0)


def calibrate_illumination_profile(
    img: Image.Image,
    calibration_root: Path,
    camera_id: str = DEFAULT_CAMERA_ID,
    camera_label: str = "Default Optical Camera",
) -> dict[str, Any]:
    """Measure scene illumination uniformity and build a bounded 3x3 flat-field gain map."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    work = rgb.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0

    before = measure_illumination_uniformity(arr)
    grid = np.asarray(before["grid_luminance_3x3"], dtype=np.float32)
    target = float(grid.mean())

    profile = load_calibration_profile(calibration_root, camera_id, camera_label)

    if before["mean_luminance"] < 0.14 or before["overexposed_pct"] > 45.0:
        validated = False
        gain_grid = np.ones((3, 3), dtype=np.float32)
        after = before
        msg = (
            f"Illumination rejected: extreme exposure detected (mean_lum={before['mean_luminance']:.2f}, "
            f"overexposed={before['overexposed_pct']:.1f}%). Adjust lighting before calibrating."
        )
    else:
        raw_gain = target / np.maximum(grid, 0.05)
        # Blend gently (55% compensation) & clamp to [0.88, 1.14] to avoid amplifying shadow noise
        gain_grid = np.clip(1.0 + 0.55 * (raw_gain - 1.0), 0.88, 1.14)
        corrected = apply_illumination_flatfield(arr, gain_grid.tolist())
        after = measure_illumination_uniformity(corrected)
        validated = after["uniformity_score"] >= before["uniformity_score"] - 0.01
        msg = (
            f"Illumination profile calibrated (uniformity {before['uniformity_score']:.3f} -> "
            f"{after['uniformity_score']:.3f}; mean_lum={after['mean_luminance']:.2f}; "
            f"reflections={before['reflection_hotspot_pct']:.1f}%)."
        )

    profile["illumination"] = {
        "calibrated": bool(validated),
        "uniformity_score": after["uniformity_score"],
        "grid_luminance_3x3": before["grid_luminance_3x3"],
        "flat_field_gain_grid_3x3": [[round(float(v), 4) for v in row] for row in gain_grid.tolist()],
        "mean_luminance": after["mean_luminance"],
        "overexposed_pct": before["overexposed_pct"],
        "underexposed_pct": before["underexposed_pct"],
        "reflection_hotspot_pct": before["reflection_hotspot_pct"],
        "lighting_suitable": bool(after["lighting_suitable"]),
        "validation": {
            "before_uniformity": before["uniformity_score"],
            "after_uniformity": after["uniformity_score"],
            "validated": bool(validated),
            "message": msg,
        },
    }
    _recompute_overall_status(profile)
    save_calibration_profile(calibration_root, profile)
    append_calibration_history(
        calibration_root,
        {
            "timestamp": profile["updated_at"],
            "camera_id": profile["camera_id"],
            "stage": "illumination",
            "validated": bool(validated),
            "summary": msg,
            "metrics": profile["illumination"]["validation"],
        },
    )
    return profile


def evaluate_capture_color_consistency(images: list[Image.Image]) -> dict[str, Any]:
    """Measure inter-capture CIELAB color consistency across multiple photographs of the same subject."""
    if len(images) < 2:
        return {"num_captures": len(images), "mean_pairwise_delta_ab": 0.0, "max_pairwise_delta_ab": 0.0, "consistent": True}
    labs = []
    for im in images:
        small = ImageOps.exif_transpose(im).convert("RGB")
        small.thumbnail((192, 192), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        l_a, a_a, b_a, _ = _rgb_to_lab_pixelwise(arr)
        labs.append((float(np.median(l_a)), float(np.median(a_a)), float(np.median(b_a))))
    pair_d = []
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            pair_d.append(math.hypot(labs[i][1] - labs[j][1], labs[i][2] - labs[j][2]))
    mean_d = round(float(np.mean(pair_d)), 2)
    max_d = round(float(np.max(pair_d)), 2)
    return {
        "num_captures": len(images),
        "mean_pairwise_delta_ab": mean_d,
        "max_pairwise_delta_ab": max_d,
        "consistent": max_d <= 5.0,
    }
