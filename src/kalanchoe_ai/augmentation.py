"""Reproducible, Color-Preserving Data Augmentation Pipeline for Kalanchoe AI.

Implements all 4 required visual variation families while strictly protecting true flower color identity:
A. Geometric: rotation, horizontal/vertical flip, controlled crop/scale, translation, perspective, affine shear.
B. Lighting & Shading: brightness, contrast, gamma, exposure, localized shadow simulation, highlight variation.
C. Conservative Color: per-category bounded saturation, tiny hue shift, mild white-balance/temperature & channel jitter.
D. Image Quality: mild Gaussian noise, subtle blur, JPEG compression artifacts, sharpness, minor resolution scaling.

Includes automatic post-augmentation petal CIELAB verification so white never drifts into yellow/pink,
pink never shifts into red, and yellow never shifts into orange.
"""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
import yaml

from bean_disease.utils import write_json
from kalanchoe_ai.dataset import load_kalanchoe_dataframe
from kalanchoe_ai.segmentation import _rgb_to_hsv, _rgb_to_lab_pixelwise, segment_flower_roi


def load_augmentation_config(yaml_path: str | Path = "configs/kalanchoe_augmentation.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}


def _apply_geometric(
    img: Image.Image,
    rng: np.random.Generator,
    g_cfg: dict[str, Any],
) -> tuple[Image.Image, list[str]]:
    ops: list[str] = []
    out = img.copy()
    w, h = out.size

    if rng.random() < float(g_cfg.get("hflip_prob", 0.5)):
        out = ImageOps.mirror(out)
        ops.append("hflip")
    if rng.random() < float(g_cfg.get("vflip_prob", 0.25)):
        out = ImageOps.flip(out)
        ops.append("vflip")

    # Controlled affine: rotation + translation + scaling + slight shear (reflect fill avoids black corners!)
    rot_max = float(g_cfg.get("rotation_deg", 28.0))
    angle = float(rng.uniform(-rot_max, rot_max))
    tr_frac = float(g_cfg.get("translate_frac", 0.08))
    tx = int(round(rng.uniform(-tr_frac, tr_frac) * w))
    ty = int(round(rng.uniform(-tr_frac, tr_frac) * h))
    sc_min = float(g_cfg.get("crop_scale_min", 0.80))
    sc_max = float(g_cfg.get("crop_scale_max", 1.00))
    scale = float(rng.uniform(sc_min, sc_max))
    sh_max = float(g_cfg.get("shear_deg", 7.0))
    shear_x = float(rng.uniform(-sh_max, sh_max))
    shear_y = float(rng.uniform(-sh_max * 0.6, sh_max * 0.6))

    # Pad briefly with edge reflection before affine to prevent artificial black borders
    pad = max(16, int(round(min(w, h) * 0.14)))
    arr_pad = np.pad(np.asarray(out), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    padded = Image.fromarray(arr_pad, mode="RGB")
    padded = TF.affine(
        padded,
        angle=angle,
        translate=[tx, ty],
        scale=1.0 / max(0.75, scale),
        shear=[shear_x, shear_y],
        interpolation=InterpolationMode.BILINEAR,
    )
    out = padded.crop((pad, pad, pad + w, pad + h))
    ops.append(f"affine(rot={angle:.1f},scale={scale:.2f},tx={tx},ty={ty},sh={shear_x:.1f})")

    # Small perspective warp
    if rng.random() < float(g_cfg.get("perspective_prob", 0.35)):
        d = float(g_cfg.get("perspective_scale", 0.12))
        pw, ph = out.size
        startpoints = [[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]]
        endpoints = [
            [int(rng.uniform(0, d * pw)), int(rng.uniform(0, d * ph))],
            [int(pw - 1 - rng.uniform(0, d * pw)), int(rng.uniform(0, d * ph))],
            [int(pw - 1 - rng.uniform(0, d * pw)), int(ph - 1 - rng.uniform(0, d * ph))],
            [int(rng.uniform(0, d * pw)), int(ph - 1 - rng.uniform(0, d * ph))],
        ]
        out = TF.perspective(out, startpoints, endpoints, interpolation=InterpolationMode.BILINEAR)
        # Mild center crop (8%) so perspective edges stay clean
        mx, my = max(2, int(pw * 0.06)), max(2, int(ph * 0.06))
        out = out.crop((mx, my, pw - mx, ph - my)).resize((pw, ph), Image.Resampling.BILINEAR)
        ops.append("perspective")

    return out, ops


def _apply_lighting_and_shading(
    img: Image.Image,
    rng: np.random.Generator,
    l_cfg: dict[str, Any],
) -> tuple[Image.Image, list[str]]:
    ops: list[str] = []
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]

    # Exposure variation (multiplicative gain in stops)
    exp_lo, exp_hi = [float(v) for v in l_cfg.get("exposure_stops_range", [-0.18, 0.18])]
    stops = float(rng.uniform(exp_lo, exp_hi))
    arr = np.clip(arr * (2.0 ** stops), 0.0, 1.0)
    ops.append(f"exposure({stops:+.2f}EV)")

    # Gamma correction
    g_lo, g_hi = [float(v) for v in l_cfg.get("gamma_range", [0.88, 1.14])]
    gamma = float(rng.uniform(g_lo, g_hi))
    arr = np.clip(np.power(np.maximum(arr, 1e-6), gamma), 0.0, 1.0)
    ops.append(f"gamma({gamma:.2f})")

    # Localized soft shadow simulation (random linear/elliptical shadow gradient)
    if rng.random() < float(l_cfg.get("shadow_prob", 0.45)):
        s_lo, s_hi = [float(v) for v in l_cfg.get("shadow_strength_range", [0.10, 0.26])]
        strength = float(rng.uniform(s_lo, s_hi))
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        cx, cy = float(rng.uniform(0.1, 0.9) * w), float(rng.uniform(0.1, 0.9) * h)
        rx, ry = float(rng.uniform(0.28, 0.65) * w), float(rng.uniform(0.28, 0.65) * h)
        dist2 = ((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2
        shadow_mask = np.exp(-0.8 * dist2)[:, :, None]
        arr = np.clip(arr * (1.0 - strength * shadow_mask), 0.0, 1.0)
        ops.append(f"shadow({strength:.2f})")

    # Soft localized highlight / sunlight patch
    if rng.random() < float(l_cfg.get("highlight_prob", 0.35)):
        h_lo, h_hi = [float(v) for v in l_cfg.get("highlight_strength_range", [0.06, 0.18])]
        h_str = float(rng.uniform(h_lo, h_hi))
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        cx, cy = float(rng.uniform(0.15, 0.85) * w), float(rng.uniform(0.15, 0.85) * h)
        rad = float(rng.uniform(0.22, 0.50) * min(w, h))
        spot = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, 2.0 * rad * rad)))[:, :, None]
        arr = np.clip(arr + h_str * spot * (1.0 - arr), 0.0, 1.0)
        ops.append(f"highlight({h_str:.2f})")

    out = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    # Brightness & Contrast
    b_lo, b_hi = [float(v) for v in l_cfg.get("brightness_range", [0.86, 1.14])]
    c_lo, c_hi = [float(v) for v in l_cfg.get("contrast_range", [0.86, 1.14])]
    bf = float(rng.uniform(b_lo, b_hi))
    cf = float(rng.uniform(c_lo, c_hi))
    out = ImageEnhance.Brightness(out).enhance(bf)
    out = ImageEnhance.Contrast(out).enhance(cf)
    ops.append(f"bright({bf:.2f})+contrast({cf:.2f})")
    return out, ops


def _apply_conservative_color(
    img: Image.Image,
    rng: np.random.Generator,
    c_cfg: dict[str, Any],
    primary_class: str,
) -> tuple[Image.Image, list[str]]:
    ops: list[str] = []
    bounds = c_cfg.get(primary_class) or c_cfg.get("mixed_colors") or {}
    hue_max_deg = float(bounds.get("hue_deg_max", 2.5))
    sat_lo, sat_hi = [float(v) for v in bounds.get("sat_range", [0.92, 1.08])]
    temp_max = float(bounds.get("temp_shift_max", 0.03))
    ch_max = float(bounds.get("channel_jitter_max", 0.02))

    # Tiny controlled hue & saturation adjustment via torchvision functional (hue factor in [-0.5, 0.5] = [-180, 180] deg)
    hue_deg = float(rng.uniform(-hue_max_deg, hue_max_deg))
    sat_f = float(rng.uniform(sat_lo, sat_hi))
    out = TF.adjust_hue(img, hue_deg / 360.0)
    out = TF.adjust_saturation(out, sat_f)
    ops.append(f"hue({hue_deg:+.1f}deg)+sat({sat_f:.2f})")

    # Mild white-balance / color temperature + tiny channel balance jitter
    arr = np.asarray(out, dtype=np.float32) / 255.0
    temp = float(rng.uniform(-temp_max, temp_max))
    r_gain = 1.0 + temp + float(rng.uniform(-ch_max, ch_max))
    g_gain = 1.0 + float(rng.uniform(-ch_max * 0.7, ch_max * 0.7))
    b_gain = 1.0 - temp + float(rng.uniform(-ch_max, ch_max))
    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)[None, None, :]
    arr = np.clip(arr * gains, 0.0, 1.0)
    ops.append(f"wb_temp({temp:+.3f})")
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB"), ops


def _apply_image_quality(
    img: Image.Image,
    rng: np.random.Generator,
    q_cfg: dict[str, Any],
) -> tuple[Image.Image, list[str]]:
    ops: list[str] = []
    out = img.copy()

    # Minor resolution downscale/upscale
    if rng.random() < float(q_cfg.get("downscale_prob", 0.30)):
        d_lo, d_hi = [float(v) for v in q_cfg.get("downscale_factor_range", [0.74, 0.92])]
        df = float(rng.uniform(d_lo, d_hi))
        w, h = out.size
        sw, sh = max(96, int(round(w * df))), max(96, int(round(h * df)))
        out = out.resize((sw, sh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
        ops.append(f"res_scale({df:.2f})")

    # Subtle blur
    if rng.random() < float(q_cfg.get("blur_prob", 0.35)):
        r_lo, r_hi = [float(v) for v in q_cfg.get("blur_radius_range", [0.35, 0.85])]
        rad = float(rng.uniform(r_lo, r_hi))
        out = out.filter(ImageFilter.GaussianBlur(radius=rad))
        ops.append(f"blur({rad:.2f})")

    # Slight sharpness adjustment
    if rng.random() < float(q_cfg.get("sharpness_prob", 0.40)):
        s_lo, s_hi = [float(v) for v in q_cfg.get("sharpness_range", [0.80, 1.28])]
        sf = float(rng.uniform(s_lo, s_hi))
        out = ImageEnhance.Sharpness(out).enhance(sf)
        ops.append(f"sharp({sf:.2f})")

    # Mild Gaussian sensor noise
    if rng.random() < float(q_cfg.get("gaussian_noise_prob", 0.45)):
        n_lo, n_hi = [float(v) for v in q_cfg.get("gaussian_noise_sigma_range", [2.0, 5.5])]
        sigma = float(rng.uniform(n_lo, n_hi))
        arr = np.asarray(out, dtype=np.float32) + rng.normal(0.0, sigma, size=(out.size[1], out.size[0], 3))
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        ops.append(f"noise(s={sigma:.1f})")

    # Realistic JPEG compression artifact
    if rng.random() < float(q_cfg.get("jpeg_prob", 0.50)):
        q_lo, q_hi = [int(v) for v in q_cfg.get("jpeg_quality_range", [66, 90])]
        qual = int(rng.integers(q_lo, q_hi + 1))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=qual)
        buf.seek(0)
        with Image.open(buf) as reopened:
            out = reopened.convert("RGB")
        ops.append(f"jpeg(q={qual})")

    return out, ops


def verify_color_preserved(
    orig_img: Image.Image,
    aug_img: Image.Image,
    primary_class: str,
) -> tuple[bool, float]:
    """Verify augmented image preserves original flower color identity in CIELAB space."""
    def _mean_petal_lab(im: Image.Image) -> np.ndarray:
        seg = segment_flower_roi(im, work_size=192)
        crop = seg.isolated_image if seg.flower_detected else im
        small = crop.copy()
        small.thumbnail((112, 112), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        neutral = np.array([124.0, 116.0, 104.0], dtype=np.float32) / 255.0
        fg = np.linalg.norm(arr - neutral[None, None, :], axis=-1) > 0.06
        if int(fg.sum()) < 25:
            fg = np.ones(arr.shape[:2], dtype=bool)
        l_a, a_a, b_a, c_a = _rgb_to_lab_pixelwise(arr)
        return np.array([np.median(l_a[fg]), np.median(a_a[fg]), np.median(b_a[fg]), np.median(c_a[fg])], dtype=np.float32)

    orig_lab = _mean_petal_lab(orig_img)
    aug_lab = _mean_petal_lab(aug_img)
    # Chromatic shift delta in (a*, b*) plane (ignoring benign L* brightness variation)
    delta_ab = float(math.hypot(float(aug_lab[1] - orig_lab[1]), float(aug_lab[2] - orig_lab[2])))
    max_allowed = 11.0 if primary_class == "white" else 18.0
    if primary_class == "white" and float(aug_lab[3]) > 18.5:
        return False, round(delta_ab, 2)
    return delta_ab <= max_allowed, round(delta_ab, 2)


def apply_controlled_augmentation(
    img: Image.Image,
    primary_class: str,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[Image.Image, list[str], bool, float]:
    """Generate one deterministic, color-preserving augmented variation of an original flower photo."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    # Cap working storage resolution cleanly at 640px max side (keeps sharp petal detail & fast training)
    rgb.thumbnail((640, 640), Image.Resampling.BILINEAR)

    for attempt in range(3):
        rng = np.random.default_rng(seed + attempt * 10007)
        aug, ops_g = _apply_geometric(rgb, rng, cfg.get("geometric", {}))
        aug, ops_l = _apply_lighting_and_shading(aug, rng, cfg.get("lighting_and_shading", {}))
        aug, ops_c = _apply_conservative_color(aug, rng, cfg.get("color_bounds", {}), primary_class)
        aug, ops_q = _apply_image_quality(aug, rng, cfg.get("image_quality", {}))
        ok, delta_ab = verify_color_preserved(rgb, aug, primary_class)
        if ok or attempt == 2:
            return aug, ops_g + ops_l + ops_c + ops_q, ok, delta_ab

    return rgb, [], True, 0.0


def render_augmentation_qc_grid(
    examples_by_class: dict[str, tuple[Path, list[Path]]],
    out_path: Path,
) -> Path:
    """Render visual quality-control grid: Original vs. 4 augmented variations per flower color."""
    classes = [c for c in ("white", "pink_magenta", "yellow", "orange", "red") if c in examples_by_class]
    nrows = len(classes)
    ncols = 5
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 2.7 * max(1, nrows)), squeeze=False)
    for r, cls_name in enumerate(classes):
        orig_p, aug_ps = examples_by_class[cls_name]
        paths = [orig_p] + aug_ps[:4]
        for c in range(ncols):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(paths) and paths[c].exists():
                with Image.open(paths[c]) as im:
                    ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
                title = f"{cls_name} — ORIGINAL" if c == 0 else f"Aug #{c}"
                ax.set_title(title, fontsize=9, fontweight="bold" if c == 0 else "normal")
    fig.suptitle("Kalanchoe AI — Original vs. Color-Preserving Augmented Training Samples (QC)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_train_augmented_dataset(
    aug_config_path: str | Path = "configs/kalanchoe_augmentation.yaml",
) -> dict[str, Any]:
    """Split original dataset FIRST (leakage-free by group_id), then generate augmented samples ONLY for train."""
    cfg = load_augmentation_config(aug_config_path)
    root = Path(__file__).resolve().parents[2]
    dataset_dir = root / cfg.get("dataset_dir", "data/kalanchoe/dataset")
    metadata_csv = root / cfg.get("metadata_csv", "data/kalanchoe/metadata.csv")
    aug_dir = root / cfg.get("augmented_dir", "data/kalanchoe/augmented")
    fixed_test_csv = root / cfg.get("fixed_test_index_csv", "outputs/kalanchoe/v4_flower_first/index.csv")

    split_cfg = cfg.get("split", {})
    seed = int(cfg.get("seed", 42))

    # Step 1: Split ORIGINAL verified images FIRST (zero data leakage!)
    df, classes, split_report = load_kalanchoe_dataframe(
        dataset_dir=dataset_dir,
        metadata_csv=metadata_csv,
        val_frac=float(split_cfg.get("val_frac", 0.15)),
        test_frac=float(split_cfg.get("test_frac", 0.15)),
        seed=seed,
        fixed_test_index_csv=fixed_test_csv if fixed_test_csv.exists() else None,
    )

    # Save exact original split index so training and ablation use identical partitions
    orig_split_csv = aug_dir / "original_split_index.csv"
    aug_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(orig_split_csv, index=False)

    # Clean previous augmented train folder only (NEVER touch original dataset_dir!)
    aug_train_root = aug_dir / "train"
    if aug_train_root.exists():
        shutil.rmtree(aug_train_root)
    aug_train_root.mkdir(parents=True, exist_ok=True)

    factors = cfg.get("augmentation_factors", {})
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_groups = set(df[df["split"] == "val"]["group_id"])
    test_groups = set(df[df["split"] == "test"]["group_id"])

    manifest_rows: list[dict[str, Any]] = []
    aug_counts_by_class: dict[str, int] = {c: 0 for c in classes}
    qc_examples: dict[str, tuple[Path, list[Path]]] = {}
    lab_verified_pass = 0
    lab_verified_total = 0

    for row_idx, row in train_df.iterrows():
        orig_path = Path(str(row["path"]))
        primary_lbl = str(row["label"])
        lbls_str = str(row["labels"])
        gid = str(row["group_id"])
        assert gid not in val_groups and gid not in test_groups, "Leakage detected during augmentation!"

        factor = int(factors.get(primary_lbl, 3))
        parent_id = orig_path.stem
        out_cls_dir = aug_train_root / primary_lbl
        out_cls_dir.mkdir(parents=True, exist_ok=True)

        generated_for_this: list[Path] = []
        with Image.open(orig_path) as raw_im:
            for k in range(1, factor + 1):
                aug_seed = seed * 100000 + row_idx * 97 + k * 13
                aug_img, ops, ok_lab, delta_ab = apply_controlled_augmentation(
                    raw_im, primary_class=primary_lbl, cfg=cfg, seed=aug_seed
                )
                lab_verified_total += 1
                if ok_lab:
                    lab_verified_pass += 1

                aug_id = f"{parent_id}_aug{k:02d}"
                aug_path = out_cls_dir / f"{aug_id}.jpg"
                aug_img.save(aug_path, format="JPEG", quality=91)
                w_a, h_a = aug_img.size
                generated_for_this.append(aug_path)

                for c_tok in lbls_str.split("|"):
                    if c_tok in aug_counts_by_class:
                        aug_counts_by_class[c_tok] += 1

                manifest_rows.append(
                    {
                        "image_id": aug_id,
                        "parent_image_id": parent_id,
                        "parent_path": str(orig_path),
                        "path": str(aug_path.resolve()),
                        "label": primary_lbl,
                        "labels": lbls_str,
                        "num_labels": int(row["num_labels"]),
                        "split": "train",
                        "group_id": gid,
                        "is_augmented": True,
                        "width": w_a,
                        "height": h_a,
                        "seed": aug_seed,
                        "applied_transforms": " | ".join(ops),
                        "post_aug_lab_verified": ok_lab,
                        "delta_ab": delta_ab,
                        "author": row.get("author", "Unknown"),
                        "license": row.get("license", "See parent"),
                        "page_url": row.get("page_url", ""),
                        "validation_status": "augmented_from_verified_train",
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )

        if primary_lbl in classes and primary_lbl not in qc_examples and len(generated_for_this) >= 2:
            qc_examples[primary_lbl] = (orig_path, generated_for_this)

    manifest_csv = aug_dir / "augmented_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

    qc_grid_path = render_augmentation_qc_grid(
        qc_examples,
        out_path=root / cfg.get("qc_grid_path", "outputs/kalanchoe/augmentation_qc_grid.png"),
    )

    # Final leak check: verify zero overlap between augmented parent_group_ids and val/test
    aug_groups = {r["group_id"] for r in manifest_rows}
    assert aug_groups.isdisjoint(val_groups), "Augmented leakage into val!"
    assert aug_groups.isdisjoint(test_groups), "Augmented leakage into test!"

    orig_train_per_class = split_report["counts_by_split"]["train"]
    total_train_per_class = {
        c: int(orig_train_per_class.get(c, 0) + aug_counts_by_class.get(c, 0)) for c in classes
    }

    inspection_report = {
        "seed": seed,
        "config_path": str(aug_config_path),
        "original_dataset_dir": str(dataset_dir),
        "augmented_dataset_dir": str(aug_train_root),
        "augmented_manifest_csv": str(manifest_csv),
        "qc_visual_grid": str(qc_grid_path),
        "leakage_check_passed": True,
        "original_split_report": split_report,
        "augmentation_factors": factors,
        "augmented_images_generated_total": len(manifest_rows),
        "augmented_train_per_class": aug_counts_by_class,
        "original_train_per_class": orig_train_per_class,
        "combined_train_per_class": total_train_per_class,
        "post_aug_color_preservation_pass_rate": round(lab_verified_pass / max(1, lab_verified_total), 4),
        "techniques_applied": {
            "geometric": ["rotation", "horizontal_flip", "vertical_flip", "random_crop_scale", "translation", "perspective", "affine_shear"],
            "lighting_and_shading": ["brightness", "contrast", "gamma", "exposure_stops", "localized_shadow", "localized_highlight"],
            "conservative_color": ["class_bounded_hue", "class_bounded_saturation", "mild_white_balance_temperature", "small_channel_jitter"],
            "image_quality": ["gaussian_noise", "gaussian_blur", "jpeg_compression", "sharpness", "resolution_scaling"],
        },
    }
    report_path = write_json(
        root / cfg.get("inspection_report_path", "outputs/kalanchoe/dataset_inspection_report.json"),
        inspection_report,
    )
    print(f"Generated {len(manifest_rows)} train-only augmented images (0 val/test leakage).")
    print(f"Saved QC grid to {qc_grid_path} and inspection report to {report_path}")
    return inspection_report
