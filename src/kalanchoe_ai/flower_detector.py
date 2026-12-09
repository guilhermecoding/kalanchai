"""Flower-First Individual Flower Detection, Neural Flower Verification, Petal-Only Color Analysis,
and Intelligent Color Consolidation for Kalanchoe AI.

Processing sequence (7-step flower-first pipeline):
1. Locate the Kalanchoe plant body (succulent green foliage + floral crown anchor).
2. Propose floral regions strictly within petal-plausible color domains (excluding wood, wicker,
   terracotta/ceramic pots, sunlit yellow-green leaves, walls, windows, and glare).
3. Split touching blossoms via distance-transform watershed + IoU/containment NMS.
4. Verify each candidate with the trained Neural FlowerPresenceVerifier + OOD visual domain guard
   to reject non-flower objects (tables, cups, furniture, leaves, background bokeh).
5. Isolate ONLY petal pixels inside each verified flower region and classify with ColorAwareMobileNetV3
   + direct petal-mask CIELAB chromaticity checks (handling illumination shifts & Uncertain flowers).
6. Consolidate visually consistent flowers into `main_flower_color` and genuine `additional_flower_colors`.
7. Render tight, clean color-coded bounding boxes strictly over verified flowers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
import torch

from kalanchoe_ai.flower_verifier import LoadedFlowerVerifier
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER, KalanchoeMapping
from kalanchoe_ai.ood import extract_penultimate_embedding, score_ood_cosine_similarity
from kalanchoe_ai.segmentation import (
    NEUTRAL_BG_RGB,
    _border_connected_mask,
    _filter_flower_components,
    _local_texture_map,
    _rgb_to_hsv,
    _rgb_to_lab_pixelwise,
    locate_plant_support_zone,
)

BOX_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "pink_magenta": (225, 29, 116),
    "yellow": (234, 179, 8),
    "orange": (249, 115, 22),
    "red": (220, 38, 38),
    "white": (71, 85, 105),
    "uncertain": (100, 116, 139),
}

UNCERTAIN_UI_COLOR: dict[str, str] = {
    "primary": "#64748B",
    "soft_bg": "#F8FAFC",
    "border": "#CBD5E1",
    "text": "#334155",
}


@dataclass
class DetectedFlower:
    """Single verified flower instance with bounding box, color label, flower verifier score, and confidence."""

    flower_id: int
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in original image pixels
    class_id: str  # canonical color id OR "uncertain"
    flower_color_label: str
    simulated_bean_condition: str
    display_label: str
    confidence: float
    confidence_pct: float
    flower_verifier_prob: float
    area_ratio: float
    source_mask_hint: str
    ui_color: dict[str, str]
    petal_lab: dict[str, float]
    all_color_probs: dict[str, float]
    consolidated_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "flower_id": self.flower_id,
            "bbox": list(self.bbox),
            "class_id": self.class_id,
            "flower_color_label": self.flower_color_label,
            "simulated_bean_condition": self.simulated_bean_condition,
            "display_label": self.display_label,
            "confidence": round(self.confidence, 4),
            "confidence_pct": round(self.confidence_pct, 1),
            "flower_verifier_prob": round(self.flower_verifier_prob, 4),
            "area_ratio": round(self.area_ratio, 4),
            "source_mask_hint": self.source_mask_hint,
            "ui_color": self.ui_color,
            "petal_lab": self.petal_lab,
            "consolidated_note": self.consolidated_note,
        }


def _compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    x0 = max(box_a[0], box_b[0])
    y0 = max(box_a[1], box_b[1])
    x1 = min(box_a[2], box_b[2])
    y1 = min(box_a[3], box_b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter))


def _nms_proposals(
    proposals: list[dict[str, Any]],
    iou_threshold: float = 0.38,
    containment_threshold: float = 0.58,
) -> list[dict[str, Any]]:
    """Suppress duplicate, heavily overlapping, or nested flower bounding boxes."""
    ordered = sorted(proposals, key=lambda p: p["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        bx_c = cand["bbox"]
        area_c = max(1, (bx_c[2] - bx_c[0]) * (bx_c[3] - bx_c[1]))
        suppressed = False
        for prev in kept:
            if _compute_iou(bx_c, prev["bbox"]) >= iou_threshold:
                suppressed = True
                break
            bx_p = prev["bbox"]
            inter = max(0, min(bx_c[2], bx_p[2]) - max(bx_c[0], bx_p[0])) * max(
                0, min(bx_c[3], bx_p[3]) - max(bx_c[1], bx_p[1])
            )
            area_p = max(1, (bx_p[2] - bx_p[0]) * (bx_p[3] - bx_p[1]))
            if inter / float(min(area_c, area_p)) >= containment_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _split_mask_into_flower_instances(
    mask: np.ndarray,
    texture: np.ndarray,
    lab_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    color_hint: str,
    orig_w: int,
    orig_h: int,
    max_instances: int = 30,
) -> list[dict[str, Any]]:
    """Separate individual & overlapping blossoms inside a binary floral mask via distance-transform watershed."""
    h, w = mask.shape
    total_px = float(h * w)
    min_inst_area = max(36, int(total_px * 0.0045))
    scale_x = orig_w / float(w)
    scale_y = orig_h / float(h)
    l_arr, a_arr, b_arr, c_arr = lab_arrays

    labeled_cc, num_cc = ndimage.label(mask)
    if num_cc == 0:
        return []

    proposals: list[dict[str, Any]] = []
    for cc_id in range(1, num_cc + 1):
        comp = labeled_cc == cc_id
        comp_area = int(comp.sum())
        if comp_area < min_inst_area:
            continue

        # Reject smooth solid objects (terracotta/ceramic pots, painted walls, smooth cups, tables)
        eroded = ndimage.binary_erosion(comp, iterations=3)
        if int(eroded.sum()) >= 20:
            interior_med_tex = float(np.median(texture[eroded]))
            if interior_med_tex < 0.018:
                continue

        # Euclidean Distance Transform inside this floral cluster
        dist = ndimage.distance_transform_edt(comp).astype(np.float32)
        dist_smooth = ndimage.gaussian_filter(dist, sigma=1.6)
        max_radius = float(dist_smooth.max())
        if max_radius < 3.0:
            continue

        min_peak_dist = max(12, int(round(max(min(h, w) * 0.095, max_radius * 1.05))))
        footprint_size = max(3, min_peak_dist * 2 + 1)
        local_max = (dist_smooth == ndimage.maximum_filter(dist_smooth, size=footprint_size)) & comp
        local_max &= dist_smooth >= max(4.0, max_radius * 0.38)

        peak_labeled, num_peaks = ndimage.label(local_max)
        if num_peaks <= 1:
            sub_masks = [comp]
        else:
            _, nearest_idx = ndimage.distance_transform_edt(~local_max, return_indices=True)
            assigned = peak_labeled[nearest_idx[0], nearest_idx[1]]
            assigned = np.where(comp, assigned, 0)
            sub_masks = []
            for pid in range(1, num_peaks + 1):
                sub = assigned == pid
                if int(sub.sum()) >= min_inst_area:
                    sub_masks.append(sub)
            if not sub_masks:
                sub_masks = [comp]

        for sub in sub_masks:
            area_px = int(sub.sum())
            ys, xs = np.where(sub)
            y0_s, y1_s = int(ys.min()), int(ys.max()) + 1
            x0_s, x1_s = int(xs.min()), int(xs.max()) + 1
            bw_s = max(1, x1_s - x0_s)
            bh_s = max(1, y1_s - y0_s)
            aspect = max(bw_s / bh_s, bh_s / bw_s)
            if aspect > 3.8:
                continue
            # Reject sparse wispy streaks (fill ratio of bbox too low -> background noise/branches)
            fill_ratio = area_px / float(bw_s * bh_s)
            if fill_ratio < 0.22:
                continue

            x0 = max(0, int(round(x0_s * scale_x)))
            y0 = max(0, int(round(y0_s * scale_y)))
            x1 = min(orig_w, int(round(x1_s * scale_x)))
            y1 = min(orig_h, int(round(y1_s * scale_y)))
            if (x1 - x0) < 14 or (y1 - y0) < 14:
                continue

            petal_lab = {
                "L": round(float(np.median(l_arr[sub])), 2),
                "a": round(float(np.median(a_arr[sub])), 2),
                "b": round(float(np.median(b_arr[sub])), 2),
                "C": round(float(np.median(c_arr[sub])), 2),
            }

            # Extra physical CIELAB guard against dull wood/brown/wicker/tan masquerading as orange
            if color_hint == "orange" and (petal_lab["C"] < 42.0 or petal_lab["a"] < 14.0):
                continue
            # Extra physical CIELAB guard against greenish leaves masquerading as yellow
            if color_hint == "yellow" and (petal_lab["a"] < -14.0 or petal_lab["b"] < 34.0):
                continue

            proposals.append(
                {
                    "bbox": (x0, y0, x1, y1),
                    "sub_mask_small": sub,
                    "color_hint": color_hint,
                    "area_ratio": float(area_px / total_px),
                    "score": float(area_px / total_px),
                    "petal_lab": petal_lab,
                }
            )

    proposals = _nms_proposals(proposals, iou_threshold=0.38, containment_threshold=0.58)
    proposals.sort(key=lambda p: (p["bbox"][1] // 40, p["bbox"][0]))
    return proposals[:max_instances]


def propose_individual_flowers(
    img: Image.Image,
    work_size: int = 288,
    max_flowers: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Locate individual Kalanchoe flowers using plant-first spatial anchoring + strict physical petal masks."""
    rgb_full = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = rgb_full.size

    work_img = rgb_full.copy()
    work_img.thumbnail((work_size, work_size), Image.Resampling.BILINEAR)
    arr = np.asarray(work_img, dtype=np.float32) / 255.0

    hue, sat, val = _rgb_to_hsv(arr)
    texture = _local_texture_map(arr)
    lab_arrays = _rgb_to_lab_pixelwise(arr)
    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Step 1: Green Kalanchoe foliage mask (explicitly captures sunlit yellow-green leaves where G > R!)
    foliage_raw = (
        ((hue >= 62.0) & (hue <= 168.0) & (sat >= 0.14) & (val >= 0.10))
        | ((hue >= 50.0) & (hue < 65.0) & (g_ch > r_ch * 1.03) & (sat >= 0.16) & (val >= 0.12))
    )
    foliage_mask = ndimage.binary_closing(ndimage.binary_opening(foliage_raw, iterations=1), iterations=2)

    # Step 2: Strict physical petal masks (excluding wood, wicker, terracotta pots, sunlit green leaves)
    pink_raw = (
        (((hue >= 272.0) & (hue < 346.0)) & (sat >= 0.24) & (val >= 0.24) & (r_ch > g_ch * 1.12))
        | (((hue >= 285.0) & (hue < 352.0)) & (sat >= 0.16) & (val >= 0.56) & (r_ch > g_ch * 1.08))
    ) & (~foliage_mask)
    red_raw = (
        ((hue < 14.0) | (hue >= 346.0))
        & (sat >= 0.40)
        & (val >= 0.22)
        & (r_ch > g_ch * 1.32)
        & (r_ch > b_ch * 1.28)
        & (~foliage_mask)
        & (~pink_raw)
    )
    # Vivid floral orange ONLY (rejects wood tables, rattan/wicker chairs, terracotta pots!)
    orange_raw = (
        (hue >= 14.0)
        & (hue < 36.0)
        & (sat >= 0.56)
        & (val >= 0.46)
        & (r_ch >= 0.56)
        & ((r_ch - b_ch) >= 0.36)
        & (~foliage_mask)
    )
    # Vivid floral yellow ONLY (R >= 0.94 * G rejects sunlit yellow-green foliage & backyard bokeh!)
    yellow_raw = (
        (hue >= 36.0)
        & (hue < 59.0)
        & (sat >= 0.44)
        & (val >= 0.50)
        & (r_ch >= g_ch * 0.94)
        & ((r_ch - b_ch) >= 0.28)
        & (~foliage_mask)
    )

    all_chromatic = pink_raw | red_raw | orange_raw | yellow_raw
    bright_low_sat_all = (val >= 0.68) & (sat <= 0.22) & (~foliage_mask) & (~all_chromatic)
    smooth_white = bright_low_sat_all & (texture < 0.055)
    smooth_border_wall = _border_connected_mask(smooth_white)
    textured_white_hint = bright_low_sat_all & (~smooth_border_wall) & (texture >= 0.055)

    # Anchor candidate space to the Kalanchoe plant body (using BOTH chromatic & textured white crowns!)
    plant_zone, zone_meta = locate_plant_support_zone(foliage_mask, all_chromatic | textured_white_hint)
    pink_raw = pink_raw & plant_zone
    red_raw = red_raw & plant_zone
    orange_raw = orange_raw & plant_zone
    yellow_raw = yellow_raw & plant_zone

    bright_low_sat = bright_low_sat_all & plant_zone
    if float(smooth_border_wall.mean()) > 0.08:
        wall_margin = ndimage.binary_dilation(smooth_border_wall, iterations=3)
        white_raw = bright_low_sat & (~wall_margin)
    else:
        white_raw = textured_white_hint & plant_zone

    # Keep white proposals above the pot rim (below-foliage white pots are excluded; white bouquets above foliage preserved!)
    if zone_meta.get("anchored") and float(foliage_mask.mean()) >= 0.035:
        fy_bot = zone_meta["foliage_bbox_small"][3]
        above_pot = np.zeros_like(white_raw)
        above_pot[: max(1, int(fy_bot * 0.98)), :] = True
        white_raw = white_raw & above_pot

    all_proposals: list[dict[str, Any]] = []
    for color_hint, raw_m, is_white in (
        ("pink_magenta", pink_raw, False),
        ("red", red_raw, False),
        ("orange", orange_raw, False),
        ("yellow", yellow_raw, False),
        ("white", white_raw, True),
    ):
        cleaned = ndimage.binary_closing(ndimage.binary_opening(raw_m, iterations=1), iterations=2)
        kept = _filter_flower_components(
            cleaned, sat, val, texture, foliage_mask, is_white_mode=is_white
        )
        if float(kept.mean()) < 0.0045:
            continue
        insts = _split_mask_into_flower_instances(
            kept,
            texture=texture,
            lab_arrays=lab_arrays,
            color_hint=color_hint,
            orig_w=orig_w,
            orig_h=orig_h,
            max_instances=max_flowers,
        )
        all_proposals.extend(insts)

    final_proposals = _nms_proposals(all_proposals, iou_threshold=0.38, containment_threshold=0.58)[:max_flowers]
    stats = {
        "raw_proposals": len(all_proposals),
        "final_proposals": len(final_proposals),
        "foliage_ratio": round(float(foliage_mask.mean()), 4),
        "plant_anchor": zone_meta,
    }
    return final_proposals, stats


def _extract_contextual_crop(
    rgb_full: Image.Image,
    bbox: tuple[int, int, int, int],
    pad_frac: float = 0.15,
) -> Image.Image:
    """Extract contextual RGB crop for the Neural FlowerPresenceVerifier (sees real texture/object shape)."""
    orig_w, orig_h = rgb_full.size
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    return rgb_full.crop((max(0, x0 - px), max(0, y0 - py), min(orig_w, x1 + px), min(orig_h, y1 + py)))


def _extract_isolated_petal_crop(
    rgb_full: Image.Image,
    proposal: dict[str, Any],
    pad_frac: float = 0.08,
) -> Image.Image:
    """Crop an individual flower instance keeping ONLY its actual petal pixels (background neutralized)."""
    orig_w, orig_h = rgb_full.size
    x0, y0, x1, y1 = proposal["bbox"]
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    cx0 = max(0, x0 - px)
    cy0 = max(0, y0 - py)
    cx1 = min(orig_w, x1 + px)
    cy1 = min(orig_h, y1 + py)

    sub_mask = ndimage.binary_fill_holes(proposal["sub_mask_small"])
    soft = ndimage.gaussian_filter(
        ndimage.binary_dilation(sub_mask, iterations=1).astype(np.float32),
        sigma=0.8,
    )
    soft = np.clip(soft, 0.0, 1.0)
    mask_full = Image.fromarray((soft * 255.0).astype(np.uint8), mode="L").resize(
        (orig_w, orig_h), resample=Image.Resampling.BILINEAR
    )

    crop_rgb = np.asarray(rgb_full.crop((cx0, cy0, cx1, cy1)), dtype=np.float32)
    crop_alpha = (np.asarray(mask_full.crop((cx0, cy0, cx1, cy1)), dtype=np.float32) / 255.0)[:, :, None]
    blended = crop_rgb * crop_alpha + NEUTRAL_BG_RGB[None, None, :] * (1.0 - crop_alpha)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def _make_uncertain_info() -> dict[str, Any]:
    return {
        "flower_color_label": "Uncertain",
        "simulated_condition": "Unclassified / insufficient visual evidence",
        "display_label": "Uncertain",
        "ui_color": UNCERTAIN_UI_COLOR,
    }


def consolidate_flower_colors(
    detections: list[DetectedFlower],
    mapping: KalanchoeMapping,
) -> tuple[list[DetectedFlower], dict[str, int], dict[str, Any]]:
    """Intelligent flower-first color consolidation (Section 6).

    - Determines `main_flower_color` from verified flowers weighted by area, confidence, and verifier score.
    - Corrects warm-lighting shifts (e.g., a sunlit red flower slightly leaning orange/yellow next to a
      dominant red crown, or shadowed white slightly leaning yellow with low chroma) instead of
      hallucinating false secondary colors.
    - Preserves genuinely distinct secondary flower colors (e.g., white + pink + yellow).
    - Keeps low-confidence / unreadable flowers explicitly labeled as `uncertain`.
    """
    counts: dict[str, int] = {c: 0 for c in CANONICAL_COLOR_ORDER}
    counts["uncertain"] = 0

    if not detections:
        return detections, counts, {
            "main_flower_color": None,
            "additional_flower_colors": [],
            "uncertain_flower_count": 0,
            "uncertain_or_obscured_count": 0,
            "overall_analysis_confidence": 0.0,
            "overall_analysis_confidence_pct": 0.0,
            "is_single_color": False,
            "summary_text": "No verified Kalanchoe flowers identified.",
        }

    # 1. Compute preliminary evidence weight per known color
    color_weights: dict[str, float] = {c: 0.0 for c in CANONICAL_COLOR_ORDER}
    color_areas: dict[str, float] = {c: 0.0 for c in CANONICAL_COLOR_ORDER}
    for d in detections:
        if d.class_id in color_weights:
            w = max(0.01, d.area_ratio) * d.confidence * max(0.5, d.flower_verifier_prob)
            color_weights[d.class_id] += w
            color_areas[d.class_id] += d.area_ratio

    total_weight = sum(color_weights.values())
    dominant_cls = max(color_weights, key=lambda c: color_weights[c]) if total_weight > 0 else "uncertain"
    dominant_share = color_weights.get(dominant_cls, 0.0) / max(1e-9, total_weight)

    # 2. Illumination-consistency refinement (ONLY corrects lighting artifacts; NEVER merges genuine distinct colors!)
    consolidated: list[DetectedFlower] = []
    for d in detections:
        cls_id = d.class_id
        note = d.consolidated_note
        probs = d.all_color_probs
        lab = d.petal_lab

        # Guard A: Warm sunlight on a dominant RED plant causing a red petal cluster to look orange/yellow
        if dominant_cls == "red" and dominant_share >= 0.58 and cls_id in {"orange", "yellow"}:
            p_red = probs.get("red", 0.0)
            p_cur = probs.get(cls_id, d.confidence)
            # Only consolidate if red evidence is plausible OR petal CIELAB is reddish (high a*, not pure yellow)
            is_warm_red_shift = (
                (p_red >= 0.18 and (p_cur - p_red) < 0.30)
                or (cls_id == "orange" and lab.get("a", 0.0) >= 34.0 and p_cur < 0.88)
                or (d.source_mask_hint == "red" and p_cur < 0.85)
            )
            if is_warm_red_shift:
                cls_id = "red"
                note = "Consolidated warm-lit red petal region with dominant red floral crown."

        # Guard B: Warm lighting / shadows on a dominant WHITE plant causing pale ivory to flicker yellow
        elif dominant_cls == "white" and dominant_share >= 0.58 and cls_id == "yellow":
            p_w = probs.get("white", 0.0)
            if lab.get("C", 99.0) < 18.0 or (p_w >= 0.30 and d.confidence < 0.78):
                cls_id = "white"
                note = "Consolidated low-chroma warm-ivory petal region as White."

        # Guard C: Specular sunlight highlight on a dominant chromatic plant flickering as tiny white
        elif dominant_cls in {"red", "pink_magenta", "orange", "yellow"} and dominant_share >= 0.65 and cls_id == "white":
            p_dom = probs.get(dominant_cls, 0.0)
            # Genuine white flowers have high confidence AND low chroma C* < 16 AND low dominant-color prob!
            if d.confidence < 0.68 and (p_dom >= 0.20 or d.area_ratio < 0.012):
                cls_id = "uncertain"
                note = "Low-confidence bright highlight marked Uncertain rather than White."

        # Guard D: Shaded deep-magenta blossom on a dominant PINK/MAGENTA plant (cool b* <= 12 vs scarlet red b* > 20)
        elif dominant_cls == "pink_magenta" and dominant_share >= 0.55 and cls_id == "red":
            p_pink = probs.get("pink_magenta", 0.0)
            if lab.get("b", 99.0) <= 12.0 or (p_pink >= 0.22 and (d.confidence - p_pink) < 0.35):
                cls_id = "pink_magenta"
                note = "Consolidated shaded magenta petal cluster with dominant Pink/Magenta crown."

        # Guard E: Warm-centered yellow blossom on a dominant YELLOW plant flickering as orange
        elif dominant_cls == "yellow" and dominant_share >= 0.55 and cls_id == "orange":
            p_yel = probs.get("yellow", 0.0)
            if (lab.get("b", 0.0) >= 44.0 and lab.get("a", 99.0) <= 26.0) or (p_yel >= 0.25 and (d.confidence - p_yel) < 0.30):
                cls_id = "yellow"
                note = "Consolidated warm yellow petal cluster with dominant Yellow crown."

        # Rebuild fields if class_id was refined
        if cls_id != d.class_id:
            if cls_id == "uncertain":
                info = _make_uncertain_info()
                new_conf = min(d.confidence, 0.45)
            else:
                info = mapping.get_class_info(cls_id)
                new_conf = max(d.confidence, probs.get(cls_id, d.confidence))
            d = DetectedFlower(
                flower_id=d.flower_id,
                bbox=d.bbox,
                class_id=cls_id,
                flower_color_label=info["flower_color_label"],
                simulated_bean_condition=info["simulated_condition"],
                display_label=info["display_label"],
                confidence=float(new_conf),
                confidence_pct=float(new_conf * 100.0),
                flower_verifier_prob=d.flower_verifier_prob,
                area_ratio=d.area_ratio,
                source_mask_hint=d.source_mask_hint,
                ui_color=info["ui_color"],
                petal_lab=d.petal_lab,
                all_color_probs=d.all_color_probs,
                consolidated_note=note,
            )

        consolidated.append(d)
        if d.class_id in counts:
            counts[d.class_id] += 1
        else:
            counts["uncertain"] += 1

    # Re-index cleanly 1..N
    for idx, d in enumerate(consolidated, start=1):
        d.flower_id = idx

    # 3. Build structured Color Summary: Main Flower Color + Additional Flower Colors + Uncertain count
    known_stats: list[dict[str, Any]] = []
    total_known_area = sum(d.area_ratio for d in consolidated if d.class_id in CANONICAL_COLOR_ORDER)
    for cid in CANONICAL_COLOR_ORDER:
        grp = [d for d in consolidated if d.class_id == cid]
        if not grp:
            continue
        info = mapping.get_class_info(cid)
        grp_area = sum(d.area_ratio for d in grp)
        avg_conf = float(np.mean([d.confidence for d in grp]))
        score = sum(max(0.01, d.area_ratio) * d.confidence for d in grp)
        known_stats.append(
            {
                "class_id": cid,
                "flower_color_label": info["flower_color_label"],
                "display_label": info["display_label"],
                "simulated_bean_condition": info["simulated_condition"],
                "flower_count": len(grp),
                "confidence": round(avg_conf, 4),
                "confidence_pct": round(avg_conf * 100.0, 1),
                "share_pct": round(100.0 * grp_area / max(1e-9, total_known_area), 1),
                "is_auxiliary_uncertain": bool(info.get("always_uncertain", False)),
                "ui_color": info["ui_color"],
                "explanation": info["short_explanation"],
                "_rank_score": score,
            }
        )

    known_stats.sort(key=lambda item: (item["flower_count"], item["_rank_score"]), reverse=True)
    for item in known_stats:
        item.pop("_rank_score", None)

    main_color = known_stats[0] if known_stats else None
    additional_colors = known_stats[1:] if len(known_stats) > 1 else []
    uncertain_cnt = counts["uncertain"]

    if main_color is None:
        summary_text = f"Main flower color: Uncertain ({uncertain_cnt} uncertain detection(s)) | Additional colors: None"
        is_single = False
    elif not additional_colors:
        summary_text = f"Main flower color: {main_color['flower_color_label']} | Additional colors: None"
        is_single = True
    else:
        add_str = ", ".join(f"{c['flower_color_label']} ({c['flower_count']})" for c in additional_colors)
        summary_text = (
            f"Main flower color: {main_color['flower_color_label']} ({main_color['flower_count']}) | "
            f"Additional colors: {add_str}"
        )
        is_single = False

    # Compute overall analysis confidence across all verified flowers
    weights_conf = [max(0.01, d.area_ratio) * max(0.5, d.flower_verifier_prob) for d in consolidated]
    overall_conf = float(
        sum(w * d.confidence for w, d in zip(weights_conf, consolidated)) / max(1e-9, sum(weights_conf))
    )

    color_summary = {
        "main_flower_color": main_color,
        "additional_flower_colors": additional_colors,
        "uncertain_flower_count": uncertain_cnt,
        "uncertain_or_obscured_count": uncertain_cnt,
        "overall_analysis_confidence": round(overall_conf, 4),
        "overall_analysis_confidence_pct": round(overall_conf * 100.0, 1),
        "is_single_color": is_single,
        "summary_text": summary_text,
    }
    return consolidated, counts, color_summary


def render_annotated_flowers(
    rgb_full: Image.Image,
    detections: list[DetectedFlower],
) -> Image.Image:
    """Render crisp, presentation-ready color-coded bounding boxes and numbered labels for verified flowers ONLY."""
    canvas = rgb_full.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    orig_w, orig_h = canvas.size
    stroke = max(2, min(orig_w, orig_h) // 130)

    for det in detections:
        x0, y0, x1, y1 = det.bbox
        color_rgb = BOX_COLORS_RGB.get(det.class_id, (100, 116, 139))

        if det.class_id in {"white", "uncertain"}:
            draw.rectangle([x0 - 1, y0 - 1, x1, y1], outline=(255, 255, 255), width=stroke + 2)
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color_rgb, width=stroke)

        short_name = {
            "pink_magenta": "Pink",
            "yellow": "Yellow",
            "orange": "Orange",
            "red": "Red",
            "white": "White",
            "uncertain": "Uncertain",
        }.get(det.class_id, det.class_id)
        label_text = (
            f"#{det.flower_id} {short_name}"
            if det.class_id == "uncertain"
            else f"#{det.flower_id} {short_name} {det.confidence_pct:.0f}%"
        )

        text_bbox = draw.textbbox((0, 0), label_text)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad = 4
        ly0 = max(0, y0 - th - 2 * pad)
        lx0 = max(0, min(x0, orig_w - tw - 2 * pad - 1))
        draw.rectangle([lx0, ly0, lx0 + tw + 2 * pad, ly0 + th + 2 * pad], fill=color_rgb)
        text_fill = (15, 23, 42) if det.class_id == "yellow" else (255, 255, 255)
        draw.text((lx0 + pad, ly0 + pad), label_text, fill=text_fill)

    return canvas


@torch.no_grad()
def detect_and_count_flowers(
    img: Image.Image,
    model: torch.nn.Module,
    transform: Callable,
    classes: list[str],
    mapping: KalanchoeMapping,
    device: torch.device,
    task_type: str = "multilabel",
    min_flower_conf: float = 0.40,
    max_flowers: int = 30,
    flower_verifier: LoadedFlowerVerifier | None = None,
    ood_stats: dict[str, Any] | None = None,
    arch: str = "color_aware_mobilenet_v3_small",
    class_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Full Flower-First detection, neural non-flower rejection, petal-only classification, and consolidation."""
    rgb_full = ImageOps.exif_transpose(img).convert("RGB")
    proposals, prop_stats = propose_individual_flowers(rgb_full, max_flowers=max_flowers)

    empty_counts = {c: 0 for c in CANONICAL_COLOR_ORDER}
    empty_counts["uncertain"] = 0
    if not proposals:
        return {
            "detections": [],
            "counts_by_category": empty_counts,
            "total_flowers": 0,
            "color_summary": {
                "main_flower_color": None,
                "additional_flower_colors": [],
                "uncertain_flower_count": 0,
                "is_single_color": False,
                "summary_text": "No verified Kalanchoe flowers identified.",
            },
            "annotated_image": rgb_full,
            "proposal_stats": {**prop_stats, "rejected_by_verifier": 0, "rejected_by_ood": 0},
        }

    # Step 4A: Neural Flower-vs-Non-Flower verification on contextual crops (kills tables, pots, wicker, cups, leaves!)
    contextual_crops = [_extract_contextual_crop(rgb_full, p["bbox"]) for p in proposals]
    if flower_verifier is not None and flower_verifier.loaded:
        verifier_probs = flower_verifier.score_crops(contextual_crops)
        v_thresh = flower_verifier.threshold
    else:
        verifier_probs = np.ones((len(proposals),), dtype=np.float32)
        v_thresh = 0.0

    verified_proposals: list[dict[str, Any]] = []
    verified_vprobs: list[float] = []
    rejected_by_verifier = 0
    for prop, vp in zip(proposals, verifier_probs):
        if float(vp) < v_thresh:
            rejected_by_verifier += 1
            continue
        verified_proposals.append(prop)
        verified_vprobs.append(float(vp))

    if not verified_proposals:
        return {
            "detections": [],
            "counts_by_category": empty_counts,
            "total_flowers": 0,
            "color_summary": {
                "main_flower_color": None,
                "additional_flower_colors": [],
                "uncertain_flower_count": 0,
                "is_single_color": False,
                "summary_text": "No verified Kalanchoe flowers identified.",
            },
            "annotated_image": rgb_full,
            "proposal_stats": {
                **prop_stats,
                "rejected_by_verifier": rejected_by_verifier,
                "rejected_by_ood": 0,
            },
        }

    # Step 5: Petal-only crop extraction + ColorAwareMobileNetV3 batch classification + OOD domain check
    petal_crops = [_extract_isolated_petal_crop(rgb_full, p) for p in verified_proposals]
    batch = torch.stack([transform(c) for c in petal_crops], dim=0).to(device)
    model.eval()
    logits = model(batch).float()
    probs_mat = (
        torch.sigmoid(logits).cpu().numpy()
        if task_type == "multilabel"
        else logits.softmax(dim=1).cpu().numpy()
    )

    # Optional per-crop OOD embedding check when ood_stats is provided
    crop_ood_sims: list[float | None] = [None] * len(verified_proposals)
    ood_min_sim = 0.0
    if ood_stats is not None:
        try:
            embs = extract_penultimate_embedding(model, batch, arch).cpu().numpy()
            for idx_e in range(len(embs)):
                sim, thresh = score_ood_cosine_similarity(embs[idx_e], ood_stats)
                crop_ood_sims[idx_e] = sim
                if thresh is not None:
                    ood_min_sim = thresh * 0.72  # relaxed for single tight flower crop vs whole cluster
        except Exception:
            crop_ood_sims = [None] * len(verified_proposals)

    raw_detections: list[DetectedFlower] = []
    rejected_by_ood = 0
    thresh_map = class_thresholds or {}
    for prop, vprob, prob_vec, c_sim in zip(verified_proposals, verified_vprobs, probs_mat, crop_ood_sims):
        plab = prop.get("petal_lab", {})
        is_achromatic_white_petals = (
            plab.get("L", 0.0) >= 64.0
            and abs(plab.get("a", 99.0)) <= 6.5
            and plab.get("C", 99.0) <= 15.0
        )

        # Reject crops clearly outside Kalanchoe floral embedding domain.
        # Underrepresented white petals verified by the 100%-precision FlowerPresenceVerifier (vprob >= 0.65)
        # are allowed slightly lower cosine floor (0.34) so genuine white blossoms are not falsely dropped.
        eff_ood_min = min(ood_min_sim, 0.34) if (is_achromatic_white_petals and vprob >= 0.65) else ood_min_sim
        if c_sim is not None and eff_ood_min > 0.0 and c_sim < eff_ood_min and vprob < 0.82:
            rejected_by_ood += 1
            continue

        all_probs = {classes[i]: float(prob_vec[i]) for i in range(len(classes))}

        # Threshold-calibrated scoring prevents over-optimistic classes (e.g., pink_magenta thresh=0.70)
        # from stealing crops from better-calibrated classes (e.g., orange, red, yellow, white).
        cal_scores = np.zeros_like(prob_vec, dtype=np.float32)
        for i, cname in enumerate(classes):
            th = float(thresh_map.get(cname, 0.50))
            # Center probabilities around each class's calibrated validation threshold
            cal_scores[i] = float(prob_vec[i]) - (th - 0.50) * 0.65

        # Petal-only CIELAB hue-angle & chroma physical refinement for the 5 known confusion pairs:
        #   White vs pale yellow/pink | Pink vs Red | Red vs Orange | Yellow vs Orange
        L_val = float(plab.get("L", 50.0))
        a_val = float(plab.get("a", 0.0))
        b_val = float(plab.get("b", 0.0))
        C_val = float(plab.get("C", 0.0))
        hue_deg = math.degrees(math.atan2(b_val, a_val)) if C_val >= 8.0 else 0.0

        cls_to_idx = {c: i for i, c in enumerate(classes)}
        if C_val >= 22.0:
            # 1. Pink/Magenta vs Scarlet Red: cool/neutral b* (hue_deg <= 14 deg) is Pink/Magenta; warm scarlet (20..39 deg) is Red
            if "pink_magenta" in cls_to_idx and "red" in cls_to_idx:
                if a_val >= 16.0 and b_val <= 10.0:
                    cal_scores[cls_to_idx["pink_magenta"]] += 0.14
                    cal_scores[cls_to_idx["red"]] -= 0.10
                elif a_val >= 34.0 and 18.0 <= hue_deg <= 38.5 and b_val >= 14.0:
                    cal_scores[cls_to_idx["red"]] += 0.12
                    cal_scores[cls_to_idx["pink_magenta"]] -= 0.12
            # 2. Vivid Orange vs Scarlet Red: orange petals have higher CIELAB hue angle (40..63 deg, b* >= 36)
            if "orange" in cls_to_idx and "red" in cls_to_idx:
                if 41.0 <= hue_deg <= 64.0 and b_val >= 36.0 and a_val >= 18.0:
                    cal_scores[cls_to_idx["orange"]] += 0.16
                    cal_scores[cls_to_idx["red"]] -= 0.10
                elif hue_deg < 35.0 and a_val >= 38.0:
                    cal_scores[cls_to_idx["red"]] += 0.12
                    cal_scores[cls_to_idx["orange"]] -= 0.10
            # 3. Pure Yellow vs Orange: yellow petals sit at hue_deg >= 67 deg (high b* >= 44, low a* <= 20)
            if "yellow" in cls_to_idx and "orange" in cls_to_idx:
                if hue_deg >= 67.0 and b_val >= 42.0 and a_val <= 22.0:
                    cal_scores[cls_to_idx["yellow"]] += 0.16
                    cal_scores[cls_to_idx["orange"]] -= 0.12

        order = np.argsort(cal_scores)[::-1]
        top_i = int(order[0])
        second_i = int(order[1]) if len(order) > 1 else top_i
        pred_cls = classes[top_i]
        conf = float(prob_vec[top_i])
        second_conf = float(prob_vec[second_i]) if second_i != top_i else 0.0

        # Protect genuinely achromatic white petals from class-imbalance bias
        p_white = all_probs.get("white", 0.0)
        if pred_cls != "white" and is_achromatic_white_petals and (p_white >= 0.20 or prop.get("color_hint") == "white"):
            pred_cls = "white"
            conf = max(p_white, 0.60)
        elif pred_cls == "white" and C_val >= 24.0 and (a_val >= 14.0 or b_val >= 28.0):
            # Saturated chromatic petal cannot be pure white -> fall back to runner-up chromatic prediction
            pred_cls = classes[second_i]
            conf = second_conf

        # If calibrated CIELAB-backed winner won cleanly over raw argmax, reflect bounded support
        if pred_cls != "white" and conf < min_flower_conf and float(cal_scores[top_i]) >= 0.45:
            conf = max(conf, 0.46)

        # Case C: Mark ambiguous / poorly lit / low-confidence verified flowers as "uncertain"
        if conf < min_flower_conf or (conf < 0.48 and (float(cal_scores[top_i]) - float(cal_scores[second_i])) < 0.06):
            pred_cls = "uncertain"
            info = _make_uncertain_info()
        else:
            info = mapping.get_class_info(pred_cls)

        det = DetectedFlower(
            flower_id=len(raw_detections) + 1,
            bbox=prop["bbox"],
            class_id=pred_cls,
            flower_color_label=info["flower_color_label"],
            simulated_bean_condition=info["simulated_condition"],
            display_label=info["display_label"],
            confidence=conf,
            confidence_pct=conf * 100.0,
            flower_verifier_prob=vprob,
            area_ratio=prop["area_ratio"],
            source_mask_hint=prop["color_hint"],
            ui_color=info["ui_color"],
            petal_lab=prop.get("petal_lab", {}),
            all_color_probs=all_probs,
        )
        raw_detections.append(det)

    # Step 6: Intelligent Color Consolidation
    consolidated, counts, color_summary = consolidate_flower_colors(raw_detections, mapping)

    # Step 7: Render crisp flower-only annotated image
    annotated = render_annotated_flowers(rgb_full, consolidated)
    return {
        "detections": [d.to_dict() for d in consolidated],
        "counts_by_category": counts,
        "total_flowers": len(consolidated),
        "color_summary": color_summary,
        "annotated_image": annotated,
        "proposal_stats": {
            **prop_stats,
            "rejected_by_verifier": rejected_by_verifier,
            "rejected_by_ood": rejected_by_ood,
            "verifier_active": bool(flower_verifier is not None and flower_verifier.loaded),
        },
    }
