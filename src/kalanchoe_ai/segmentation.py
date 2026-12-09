"""Floral Region-of-Interest (ROI) segmentation separating Kalanchoe blossoms from pots and background.

Design goals:
- Isolate flower blossom clusters (pink/magenta, yellow, orange, red, and white) from ceramic/terracotta/
  plastic pots, tables, walls, hands, soil, and background clutter.
- Neutralize non-flower pixels to the exact ImageNet channel mean RGB (124, 116, 104), which maps to
  ~0.0 after standard ImageNet normalization so the CNN cannot rely on pot or background shortcuts.
- Return a structured segmentation result including bounding box, floral coverage ratio, isolated crop,
  and visual overlay for transparent inspection in the Kalanchoe AI UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

# Neutral canvas color equal to ImageNet mean * 255 -> ~0.0 after Normalize(MEAN, STD)
NEUTRAL_BG_RGB = np.array([124.0, 116.0, 104.0], dtype=np.float32)


@dataclass
class FlowerSegmentationResult:
    """Output of floral foreground isolation."""

    flower_detected: bool
    isolated_image: Image.Image
    overlay_image: Image.Image
    bbox: tuple[int, int, int, int] | None  # (x0, y0, x1, y1) in original image coords
    flower_area_ratio: float
    foliage_area_ratio: float
    background_suppressed_ratio: float
    mode: str  # "chromatic_floral" | "white_floral" | "multi_floral" | "no_flower"
    reason: str
    detected_color_regions: dict[str, dict[str, Any]] | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "flower_detected": self.flower_detected,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "flower_area_ratio": round(self.flower_area_ratio, 4),
            "foliage_area_ratio": round(self.foliage_area_ratio, 4),
            "background_suppressed_ratio": round(self.background_suppressed_ratio, 4),
            "mode": self.mode,
            "reason": self.reason,
            "detected_color_regions": self.detected_color_regions or {},
        }


def _rgb_to_hsv(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert float32 RGB array in [0, 1] to (hue_deg [0, 360), sat [0, 1], val [0, 1])."""
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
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
    return hue, sat, val


def _local_texture_map(arr: np.ndarray) -> np.ndarray:
    """Compute local spatial gradient magnitude (petals have richer micro-texture than smooth pots/walls)."""
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    grad = np.hypot(gx, gy)
    return ndimage.uniform_filter(grad, size=7)


def _border_connected_mask(candidate_mask: np.ndarray) -> np.ndarray:
    """Return subset of `candidate_mask` components that touch any image border."""
    labeled, num = ndimage.label(candidate_mask)
    if num == 0:
        return np.zeros_like(candidate_mask, dtype=bool)
    border_labels = set(np.unique(labeled[0, :]))
    border_labels.update(np.unique(labeled[-1, :]))
    border_labels.update(np.unique(labeled[:, 0]))
    border_labels.update(np.unique(labeled[:, -1]))
    border_labels.discard(0)
    if not border_labels:
        return np.zeros_like(candidate_mask, dtype=bool)
    return np.isin(labeled, list(border_labels))


def _rgb_to_lab_pixelwise(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert float32 sRGB [0, 1] array (H, W, 3) to CIELAB (L*, a*, b*, Chroma C*)."""
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 1e-8)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 1e-8)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 1e-8)), (kappa * z + 16.0) / 116.0)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    chroma = np.hypot(a_star, b_star)
    return l_star, a_star, b_star, chroma


def locate_plant_support_zone(
    foliage_mask: np.ndarray,
    vivid_floral_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Locate the primary Kalanchoe plant body (compact foliage + floral crown) to reject distant clutter.

    When a potted or garden Kalanchoe plant is photographed in a room (tables, wicker chairs, cups,
    window frames, distant backyard trees), the Kalanchoe flowers sit directly above or embedded in
    the plant's main succulent foliage cluster. For close-up macro photos (little or no foliage),
    falls back cleanly to the entire frame.
    """
    h, w = foliage_mask.shape
    total_px = float(h * w)
    labeled, num = ndimage.label(foliage_mask)
    if num == 0 or float(foliage_mask.mean()) < 0.035:
        return np.ones((h, w), dtype=bool), {"anchored": False, "reason": "closeup_or_no_foliage"}

    # Score foliage components: favor compact, central, darker/rich succulent green leaves near vivid flowers
    vivid_dil = ndimage.binary_dilation(vivid_floral_mask, iterations=max(8, min(h, w) // 16))
    has_vivid = float(vivid_floral_mask.mean()) >= 0.008
    best_id = -1
    best_score = -1.0
    for cid in range(1, num + 1):
        comp = labeled == cid
        area = int(comp.sum())
        if area < int(total_px * 0.015):
            continue
        ys, xs = np.where(comp)
        cy = float(ys.mean() / h)
        cx = float(xs.mean() / w)
        # Penalize distant top-edge sky/yard canopy or extreme corners
        center_w = 1.0 - 0.55 * min(1.0, abs(cx - 0.5) * 1.4 + (0.35 if cy < 0.22 else 0.0))
        vivid_touch = float(vivid_dil[comp].mean()) if has_vivid else 0.0
        floral_bonus = 1.0 + 2.5 * vivid_touch
        score = (area / total_px) * max(0.2, center_w) * floral_bonus
        if score > best_score:
            best_score = score
            best_id = cid

    if best_id < 0:
        return np.ones((h, w), dtype=bool), {"anchored": False, "reason": "no_primary_foliage"}

    primary_foliage = labeled == best_id
    # Include nearby foliage components that belong to the same plant pot
    pf_ys, pf_xs = np.where(primary_foliage)
    fy0, fy1 = int(pf_ys.min()), int(pf_ys.max())
    fx0, fx1 = int(pf_xs.min()), int(pf_xs.max())
    fw = max(1, fx1 - fx0)
    fh = max(1, fy1 - fy0)

    # Plant floral crown grows ABOVE and AROUND the foliage — NEVER down on the table/pot below fy1!
    zx0 = max(0, int(round(fx0 - 0.35 * fw)))
    zx1 = min(w, int(round(fx1 + 0.35 * fw)))
    zy0 = max(0, int(round(fy0 - 1.25 * fh)))
    zy1 = min(h, int(round(fy1 + 0.08 * fh)))

    # If the foliage spans almost the entire frame (>55% width and >50% height), keep generous lateral bounds
    if (fw / float(w)) > 0.65 and (fh / float(h)) > 0.55:
        return np.ones((h, w), dtype=bool), {"anchored": False, "reason": "full_frame_foliage_bed"}

    zone = np.zeros((h, w), dtype=bool)
    zone[zy0:zy1, zx0:zx1] = True
    # Also allow any pixels immediately dilated from the primary foliage
    zone |= ndimage.binary_dilation(primary_foliage, iterations=max(6, min(h, w) // 24))
    return zone, {
        "anchored": True,
        "foliage_bbox_small": [fx0, fy0, fx1, fy1],
        "zone_bbox_small": [zx0, zy0, zx1, zy1],
        "zone_coverage": round(float(zone.mean()), 4),
    }


def _filter_flower_components(
    mask: np.ndarray,
    sat: np.ndarray,
    val: np.ndarray,
    texture: np.ndarray,
    foliage_mask: np.ndarray,
    is_white_mode: bool = False,
) -> np.ndarray:
    """Score connected components to keep genuine floral clusters and drop pots, soil, and noise."""
    h, w = mask.shape
    total_px = float(h * w)
    min_area = max(16, int(total_px * 0.0018))

    labeled, num = ndimage.label(mask)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)

    foliage_near = ndimage.binary_dilation(foliage_mask, iterations=max(4, min(h, w) // 25))
    has_foliage = float(foliage_mask.mean()) >= 0.02
    foliage_y_center = (
        float(np.where(foliage_mask)[0].mean() / h) if has_foliage else 0.65
    )

    comp_scores: list[tuple[int, float, int, float]] = []
    for comp_id in range(1, num + 1):
        comp = labeled == comp_id
        area = int(comp.sum())
        if area < min_area:
            continue

        ys, xs = np.where(comp)
        cy = float(ys.mean() / h)
        cx = float(xs.mean() / w)
        touches_bottom_heavily = float(comp[-3:, :].sum()) / max(1, w * 3) > 0.25

        mean_sat = float(sat[comp].mean())
        mean_val = float(val[comp].mean())
        mean_tex = float(texture[comp].mean())
        foliage_adj = float(foliage_near[comp].mean())

        # Reject smooth/flat uniform surfaces (e.g., ceramic/terracotta pots, painted walls, tables)
        if mean_tex < 0.07:
            continue
        eroded = ndimage.binary_erosion(comp, iterations=3)
        if int(eroded.sum()) >= 20 and float(np.median(texture[eroded])) < 0.018:
            continue

        # Smooth region sitting in the lower half or touching bottom below foliage is likely a pot/table
        if not is_white_mode:
            if touches_bottom_heavily and cy > max(0.72, foliage_y_center + 0.10) and mean_tex < 0.18:
                continue
            # Dull/smooth terracotta, ceramic, or wooden container heuristic
            if mean_val < 0.72 and cy > 0.55 and mean_tex < 0.16 and foliage_adj < 0.15:
                continue
            if mean_sat < 0.42 and mean_val < 0.58 and cy > 0.58 and mean_tex < 0.18:
                continue
        else:
            # White mode: reject smooth flat white background/pot unless textured & near foliage
            if mean_tex < 0.08 and foliage_adj < 0.15:
                continue
            if touches_bottom_heavily and cy > 0.72 and foliage_adj < 0.25:
                continue

        # Favor centered/upper flower heads with rich petal color, texture, and botanical proximity
        center_bonus = 1.0 - 0.35 * min(1.0, abs(cx - 0.5) + max(0.0, cy - 0.62))
        botanical_bonus = 1.0 + (0.45 * foliage_adj if has_foliage else 0.0)
        chroma_factor = (mean_val * (0.4 + mean_tex)) if is_white_mode else (mean_sat * mean_val * (0.35 + mean_tex))
        score = (area / total_px) * chroma_factor * center_bonus * botanical_bonus
        comp_scores.append((comp_id, score, area, cy))

    if not comp_scores:
        return np.zeros_like(mask, dtype=bool)

    comp_scores.sort(key=lambda item: item[1], reverse=True)
    best_score = comp_scores[0][1]

    keep_ids = [
        cid for cid, sc, _, _ in comp_scores
        if sc >= best_score * 0.15
    ]
    return np.isin(labeled, keep_ids)


def segment_flower_roi(
    img: Image.Image,
    work_size: int = 256,
    pad_frac: float = 0.12,
    min_flower_ratio: float = 0.012,
) -> FlowerSegmentationResult:
    """Segment *Kalanchoe blossfeldiana* blossoms from pots and background and return isolated ROI.

    Args:
        img: Input PIL photograph.
        work_size: Working maximum side length for fast CPU segmentation (~10-20 ms).
        pad_frac: Relative padding around the flower bounding box.
        min_flower_ratio: Minimum fraction of image pixels required to confirm flower presence.
    """
    rgb_full = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = rgb_full.size

    # Downscale copy for fast morphological segmentation
    work_img = rgb_full.copy()
    work_img.thumbnail((work_size, work_size), Image.Resampling.BILINEAR)
    w, h = work_img.size
    arr = np.asarray(work_img, dtype=np.float32) / 255.0

    hue, sat, val = _rgb_to_hsv(arr)
    texture = _local_texture_map(arr)
    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # 1. Green succulent foliage mask (includes sunlit yellow-green leaves where G > R!)
    foliage_raw = (
        ((hue >= 62.0) & (hue <= 168.0) & (sat >= 0.14) & (val >= 0.10))
        | ((hue >= 50.0) & (hue < 65.0) & (g_ch > r_ch * 1.03) & (sat >= 0.16) & (val >= 0.12))
    )
    foliage_mask = ndimage.binary_opening(foliage_raw, iterations=1)
    foliage_mask = ndimage.binary_closing(foliage_mask, iterations=2)
    foliage_ratio = float(foliage_mask.mean())

    # 2. Strict physical floral petal masks (excluding wood/wicker/terracotta/sunlit green leaves/blue pots)
    vivid_red_pink = (
        ((hue < 14.0) | (hue >= 268.0))
        & (sat >= 0.28)
        & (val >= 0.22)
        & (r_ch > g_ch * 1.12)
    )
    pastel_pink = (
        (hue >= 285.0)
        & (hue < 352.0)
        & (sat >= 0.16)
        & (val >= 0.55)
        & (r_ch > g_ch * 1.08)
    )
    red_pink_mask = vivid_red_pink | pastel_pink
    # Vivid floral orange ONLY: excludes low-chroma warm wood tables, wicker chairs, rattan & terracotta pots!
    orange_mask = (
        (hue >= 14.0)
        & (hue < 36.0)
        & (sat >= 0.56)
        & (val >= 0.46)
        & (r_ch >= 0.56)
        & ((r_ch - b_ch) >= 0.36)
    )
    # Vivid floral yellow ONLY: R >= 0.94 * G physically excludes sunlit yellow-green leaves!
    yellow_mask = (
        (hue >= 36.0)
        & (hue < 59.0)
        & (sat >= 0.44)
        & (val >= 0.50)
        & (r_ch >= g_ch * 0.94)
        & ((r_ch - b_ch) >= 0.28)
    )

    chromatic_raw_all = (red_pink_mask | orange_mask | yellow_mask) & (~foliage_mask)
    bright_low_sat = (val >= 0.68) & (sat <= 0.22) & (~foliage_mask) & (~chromatic_raw_all)
    smooth_white = bright_low_sat & (texture < 0.055)
    smooth_border_wall = _border_connected_mask(smooth_white)
    textured_white_hint = bright_low_sat & (~smooth_border_wall) & (texture >= 0.055)

    plant_zone, _ = locate_plant_support_zone(foliage_mask, chromatic_raw_all | textured_white_hint)
    chromatic_raw = chromatic_raw_all & plant_zone
    chromatic_clean = ndimage.binary_opening(chromatic_raw, iterations=1)
    chromatic_clean = ndimage.binary_closing(chromatic_clean, iterations=2)
    chromatic_kept = _filter_flower_components(
        chromatic_clean, sat, val, texture, foliage_mask, is_white_mode=False
    )
    chromatic_ratio = float(chromatic_kept.mean())

    # White blossom candidate mask strictly within the Kalanchoe plant support zone
    if float(smooth_border_wall.mean()) > 0.10:
        wall_margin = ndimage.binary_dilation(smooth_border_wall, iterations=3)
        white_raw = bright_low_sat & (~wall_margin) & plant_zone
    else:
        white_raw = textured_white_hint & plant_zone
    white_clean = ndimage.binary_opening(white_raw, iterations=1)
    white_clean = ndimage.binary_closing(white_clean, iterations=2)
    white_kept = _filter_flower_components(
        white_clean, sat, val, texture, foliage_mask, is_white_mode=True
    )
    white_ratio = float(white_kept.mean())

    # Preserve BOTH chromatic and white floral clusters simultaneously for multi-color arrangements!
    has_chromatic = chromatic_ratio >= min_flower_ratio
    has_white = white_ratio >= max(min_flower_ratio, 0.022)

    if has_chromatic and has_white:
        selected_mask = chromatic_kept | white_kept
        mode = "multi_floral"
        reason = "Isolated both colored and white floral clusters from pot and background."
    elif has_chromatic:
        selected_mask = chromatic_kept
        mode = "chromatic_floral"
        reason = "Isolated chromatic flower cluster from foliage, pot, and background."
    elif has_white:
        selected_mask = white_kept
        mode = "white_floral"
        reason = "Isolated white floral blossom cluster (excluded border-connected background)."
    else:
        # No floral cluster detected — likely empty pot, wall, blank screen, or non-flower object
        overlay = rgb_full.copy()
        return FlowerSegmentationResult(
            flower_detected=False,
            isolated_image=rgb_full,
            overlay_image=overlay,
            bbox=None,
            flower_area_ratio=max(chromatic_ratio, white_ratio),
            foliage_area_ratio=foliage_ratio,
            background_suppressed_ratio=0.0,
            mode="no_flower",
            reason="No Kalanchoe flower blossom region could be isolated from the pot or background.",
            detected_color_regions={},
        )

    # Identify per-color sub-regions within the verified floral mask for multi-flower transparency
    per_color_masks = {
        "pink_magenta": chromatic_kept & (hue >= 268.0) & (hue < 344.0),
        "red": chromatic_kept & ((hue < 14.0) | (hue >= 344.0)),
        "orange": chromatic_kept & (hue >= 14.0) & (hue < 38.0),
        "yellow": chromatic_kept & (hue >= 38.0) & (hue < 65.0),
        "white": white_kept,
    }
    scale_x_pre = orig_w / float(w)
    scale_y_pre = orig_h / float(h)
    detected_color_regions: dict[str, dict[str, Any]] = {}
    for c_name, c_mask in per_color_masks.items():
        c_frac = float(c_mask.mean())
        if c_frac >= 0.02:
            c_ys, c_xs = np.where(c_mask)
            detected_color_regions[c_name] = {
                "area_ratio": round(c_frac, 4),
                "bbox": [
                    int(round(int(c_xs.min()) * scale_x_pre)),
                    int(round(int(c_ys.min()) * scale_y_pre)),
                    int(round((int(c_xs.max()) + 1) * scale_x_pre)),
                    int(round((int(c_ys.max()) + 1) * scale_y_pre)),
                ],
            }

    # Dilate slightly to preserve petal edges & fill tiny stamen/petal holes
    filled = ndimage.binary_fill_holes(selected_mask)
    soft_mask_small = ndimage.binary_dilation(filled, iterations=max(2, min(h, w) // 80)).astype(np.float32)
    soft_mask_small = ndimage.gaussian_filter(soft_mask_small, sigma=1.2)
    soft_mask_small = np.clip(soft_mask_small, 0.0, 1.0)

    flower_ratio = float(filled.mean())
    suppressed_ratio = float(1.0 - soft_mask_small.mean())

    # Map bounding box from working resolution back to original image resolution
    ys, xs = np.where(filled)
    y0_s, y1_s = int(ys.min()), int(ys.max()) + 1
    x0_s, x1_s = int(xs.min()), int(xs.max()) + 1

    scale_x = orig_w / float(w)
    scale_y = orig_h / float(h)
    x0 = int(round(x0_s * scale_x))
    y0 = int(round(y0_s * scale_y))
    x1 = int(round(x1_s * scale_x))
    y1 = int(round(y1_s * scale_y))

    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    pad_x = int(round(bw * pad_frac))
    pad_y = int(round(bh * pad_frac))
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(orig_w, x1 + pad_x)
    cy1 = min(orig_h, y1 + pad_y)

    # Upsample soft floral mask to original image resolution and composite over neutral ImageNet gray
    mask_pil = Image.fromarray((soft_mask_small * 255.0).astype(np.uint8), mode="L").resize(
        (orig_w, orig_h), resample=Image.Resampling.BILINEAR
    )
    alpha = (np.asarray(mask_pil, dtype=np.float32) / 255.0)[:, :, None]
    full_np = np.asarray(rgb_full, dtype=np.float32)
    blended = full_np * alpha + NEUTRAL_BG_RGB[None, None, :] * (1.0 - alpha)
    isolated_full = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    isolated_crop = isolated_full.crop((cx0, cy0, cx1, cy1))

    # Build visual diagnostic overlay showing dimmed pot/background + highlighted flower bbox
    overlay_alpha = 0.28 + 0.72 * alpha
    overlay_np = full_np * overlay_alpha + np.array([15.0, 23.0, 42.0], dtype=np.float32)[None, None, :] * (
        1.0 - overlay_alpha
    )
    overlay_img = Image.fromarray(np.clip(overlay_np, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(overlay_img)
    stroke = max(2, min(orig_w, orig_h) // 110)
    draw.rectangle([cx0, cy0, cx1 - 1, cy1 - 1], outline=(45, 212, 191), width=stroke)

    return FlowerSegmentationResult(
        flower_detected=True,
        isolated_image=isolated_crop,
        overlay_image=overlay_img,
        bbox=(cx0, cy0, cx1, cy1),
        flower_area_ratio=flower_ratio,
        foliage_area_ratio=foliage_ratio,
        background_suppressed_ratio=suppressed_ratio,
        mode=mode,
        reason=reason,
        detected_color_regions=detected_color_regions,
    )


def detect_floral_color_regions(
    img: Image.Image,
    min_primary_ratio: float = 0.025,
    strict_secondary: bool = False,
) -> dict[str, Any]:
    """Detect all distinct Kalanchoe flower colors present in a photograph (for curation/audit)."""
    seg = segment_flower_roi(img)
    regions = seg.detected_color_regions or {}
    color_fractions = {c: float(info["area_ratio"]) for c, info in regions.items()}
    if not color_fractions:
        return {
            "detected_colors": [],
            "color_fractions": {},
            "total_floral_fraction": float(seg.flower_area_ratio),
        }

    top_frac = max(color_fractions.values())
    sec_floor = max(0.06, top_frac * 0.35) if strict_secondary else max(0.03, top_frac * 0.25)

    detected: list[str] = []
    for c_name, frac in sorted(color_fractions.items(), key=lambda kv: kv[1], reverse=True):
        if len(detected) == 0:
            if frac >= min_primary_ratio:
                detected.append(c_name)
        else:
            # Avoid double-counting adjacent red/orange or pink/red gradients on the exact same petal
            if (c_name == "orange" and "red" in detected) or (c_name == "red" and "orange" in detected):
                if frac < max(0.07, top_frac * 0.45):
                    continue
            if (c_name == "pink_magenta" and "red" in detected) or (c_name == "red" and "pink_magenta" in detected):
                if frac < max(0.07, top_frac * 0.45):
                    continue
            if frac >= sec_floor:
                detected.append(c_name)

    return {
        "detected_colors": sorted(detected),
        "color_fractions": color_fractions,
        "total_floral_fraction": float(seg.flower_area_ratio),
    }


class IsolateFlowerROI:
    """Callable PIL transform applying floral segmentation identically during training and inference."""

    def __init__(self, work_size: int = 256, pad_frac: float = 0.12) -> None:
        self.work_size = work_size
        self.pad_frac = pad_frac

    def __call__(self, img: Image.Image) -> Image.Image:
        res = segment_flower_roi(img, work_size=self.work_size, pad_frac=self.pad_frac)
        return res.isolated_image if res.flower_detected else ImageOps.exif_transpose(img).convert("RGB")
