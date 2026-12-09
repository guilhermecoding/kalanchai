"""End-to-end Kalanchoe AI predictor supporting multi-label independent detections, floral ROI, and OOD guard."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_eval_transform
from bean_disease.models import build_model, load_checkpoint
from bean_disease.utils import get_device
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.flower_detector import detect_and_count_flowers
from kalanchoe_ai.flower_verifier import LoadedFlowerVerifier
from kalanchoe_ai.mapping import KalanchoeMapping
from kalanchoe_ai.ood import (
    check_floral_visual_signal,
    extract_penultimate_embedding,
    normalized_shannon_entropy,
    score_ood_cosine_similarity,
)
from kalanchoe_ai.segmentation import segment_flower_roi


def _pil_to_data_url(img: Image.Image, max_side: int = 320) -> str:
    copy_img = img.copy()
    copy_img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=86)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class KalanchoePredictor:
    """Validates, isolates floral ROI(s), runs multi-label or single-label CNN inference, and maps states."""

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/kalanchoe/best.pt",
        mapping_path: str | Path = "configs/kalanchoe_mapping.json",
        device: str | torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.mapping_path = Path(mapping_path)
        self.mapping = KalanchoeMapping.load(self.mapping_path)
        self.device = device if isinstance(device, torch.device) else get_device(device)

        self.model = None
        self.classes: list[str] = []
        self.arch: str = "mobilenet_v3_small"
        self.task_type: str = "multilabel"
        self.checkpoint_epoch: int = -1
        self.ood_stats: dict[str, Any] | None = None
        self.class_thresholds: dict[str, float] = {}
        self.use_flower_roi: bool = True
        self.cfg = ExperimentConfig(arch=self.arch)
        self.transform = build_eval_transform(self.cfg)
        self.model_loaded = False
        verifier_ckpt = self.checkpoint_path.parent / "flower_verifier.pt"
        self.flower_verifier = LoadedFlowerVerifier(checkpoint_path=verifier_ckpt, device=self.device)

        if self.checkpoint_path.exists():
            self._load_model()

    def _load_model(self) -> None:
        ckpt = load_checkpoint(self.checkpoint_path, map_location=self.device)
        self.classes = list(ckpt["classes"])
        self.arch = str(ckpt.get("arch", "mobilenet_v3_small"))
        self.task_type = str(ckpt.get("task_type", "single_label"))
        self.checkpoint_epoch = int(ckpt.get("epoch", -1))
        self.ood_stats = ckpt.get("ood_stats")
        self.class_thresholds = {str(k): float(v) for k, v in (ckpt.get("class_thresholds") or {}).items()}
        self.use_flower_roi = bool(ckpt.get("use_flower_roi", True))
        raw_cfg = dict(ckpt.get("config", {}))
        if raw_cfg.get("arch") == "color_aware_mobilenet_v3_small":
            raw_cfg["arch"] = "mobilenet_v3_small"
        fallback_arch = "mobilenet_v3_small" if self.arch == "color_aware_mobilenet_v3_small" else self.arch
        self.cfg = ExperimentConfig.from_dict(raw_cfg) if raw_cfg else ExperimentConfig(arch=fallback_arch)
        self.transform = build_eval_transform(self.cfg)

        if self.arch == "color_aware_mobilenet_v3_small":
            model = ColorAwareMobileNetV3(
                num_classes=len(self.classes),
                pretrained=False,
                dropout=self.cfg.dropout,
            ).to(self.device)
        else:
            model = build_model(
                arch=self.arch,
                num_classes=len(self.classes),
                pretrained=False,
                dropout=self.cfg.dropout,
            ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.model = model
        self.model_loaded = True

    def reload_mapping(self) -> None:
        self.mapping = KalanchoeMapping.load(self.mapping_path)

    @torch.no_grad()
    def predict_pil(self, img: Image.Image, filename: str = "uploaded_image") -> dict[str, Any]:
        if not self.model_loaded or self.model is None:
            raise RuntimeError(
                f"No trained Kalanchoe model checkpoint found at {self.checkpoint_path}. "
                "Run `python scripts/kalanchoe_train.py` first."
            )

        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        width, height = rgb.size
        min_dim = int(self.mapping.thresholds.get("min_image_dim", 64))
        if width < min_dim or height < min_dim:
            raise ValueError(
                f"Image dimensions ({width}x{height}px) are below the minimum {min_dim}x{min_dim}px."
            )

        # 1. Isolate flower ROI(s) — preserving BOTH white and chromatic clusters while removing pot & background
        seg = segment_flower_roi(rgb)
        is_flower_like, floral_reason, visual_stats = check_floral_visual_signal(rgb)
        if not seg.flower_detected:
            is_flower_like = False
            floral_reason = seg.reason

        # 2. Exact training/validation preprocessing on isolated flower ROI
        model_input_img = seg.isolated_image if (self.use_flower_roi and seg.flower_detected) else rgb
        tensor = self.transform(model_input_img).unsqueeze(0).to(self.device)

        # 3. Neural network inference + 576-D penultimate embedding extraction
        logits = self.model(tensor).float()
        embedding = extract_penultimate_embedding(self.model, tensor, self.arch)[0].cpu().numpy()
        ood_sim, ood_thresh = score_ood_cosine_similarity(embedding, self.ood_stats)

        if self.task_type == "multilabel":
            probs_np = torch.sigmoid(logits)[0].cpu().numpy()
            prob_by_cls = {c: float(probs_np[i]) for i, c in enumerate(self.classes)}
            norm_entropy = normalized_shannon_entropy(probs_np)
            top_conf = float(probs_np.max()) if len(probs_np) else 0.0
            default_t = float(self.mapping.thresholds.get("multilabel_default_threshold", 0.48))

            resolved = self.mapping.resolve_multilabel_prediction(
                probs_by_class=prob_by_cls,
                per_class_thresholds=self.class_thresholds,
                ood_similarity=ood_sim,
                ood_threshold=ood_thresh,
                is_flower_like=is_flower_like,
                floral_reason=floral_reason,
            )
        else:
            probs_np = logits.softmax(dim=1)[0].cpu().numpy()
            prob_by_cls = {c: float(probs_np[i]) for i, c in enumerate(self.classes)}
            norm_entropy = normalized_shannon_entropy(probs_np)
            top_idx = int(probs_np.argmax())
            raw_top_class = self.classes[top_idx]
            top_conf = float(probs_np[top_idx])
            default_t = float(self.mapping.thresholds.get("min_confidence", 0.55))

            resolved = self.mapping.resolve_prediction(
                raw_class_id=raw_top_class,
                confidence=top_conf,
                normalized_entropy=norm_entropy,
                ood_similarity=ood_sim,
                ood_threshold=ood_thresh,
                is_flower_like=is_flower_like,
                floral_reason=floral_reason,
            )

        detected_ids = {c["class_id"] for c in resolved.get("detected_categories", [])}
        probabilities_list: list[dict[str, Any]] = []
        for cid in self.mapping.supported_class_ids():
            info = self.mapping.get_class_info(cid)
            prob_val = prob_by_cls.get(cid, 0.0)
            thresh_val = float(self.class_thresholds.get(cid, default_t))
            probabilities_list.append(
                {
                    "class_id": cid,
                    "flower_color_label": info["flower_color_label"],
                    "simulated_condition": info["simulated_condition"],
                    "display_label": info["display_label"],
                    "probability": round(prob_val, 6),
                    "percentage": round(prob_val * 100.0, 2),
                    "threshold": round(thresh_val, 4),
                    "threshold_pct": round(thresh_val * 100.0, 1),
                    "detected": cid in detected_ids,
                    "in_trained_model": cid in prob_by_cls,
                    "ui_color": info["ui_color"],
                }
            )
        probabilities_list.sort(key=lambda item: item["probability"], reverse=True)

        # 4. Flower-First individual flower detection, neural verification, petal-only classification & consolidation
        flower_counting: dict[str, Any] = {
            "detections": [],
            "counts_by_category": {**{c: 0 for c in self.mapping.supported_class_ids()}, "uncertain": 0},
            "total_flowers": 0,
            "annotated_preview_data_url": None,
            "detector_method": "flower_first_plant_anchored_verifier_plus_color_aware_cnn",
        }
        color_summary: dict[str, Any] = {
            "main_flower_color": None,
            "additional_flower_colors": [],
            "uncertain_flower_count": 0,
            "is_single_color": False,
            "summary_text": "No verified Kalanchoe flowers identified.",
        }
        if is_flower_like and seg.flower_detected:
            fc = detect_and_count_flowers(
                img=rgb,
                model=self.model,
                transform=self.transform,
                classes=self.classes,
                mapping=self.mapping,
                device=self.device,
                task_type=self.task_type,
                min_flower_conf=0.40,
                flower_verifier=self.flower_verifier,
                ood_stats=self.ood_stats,
                arch=self.arch,
                class_thresholds=self.class_thresholds,
            )
            flower_counting = {
                "detections": fc["detections"],
                "counts_by_category": fc["counts_by_category"],
                "total_flowers": fc["total_flowers"],
                "annotated_preview_data_url": _pil_to_data_url(fc["annotated_image"], max_side=540),
                "detector_method": "flower_first_plant_anchored_verifier_plus_color_aware_cnn",
                "proposal_stats": fc["proposal_stats"],
            }
            color_summary = fc["color_summary"]

            main_c = color_summary.get("main_flower_color")
            add_cs = color_summary.get("additional_flower_colors") or []
            unc_cnt = int(color_summary.get("uncertain_flower_count", 0))

            # Synchronize final diagnosis directly from the verified Flower-First color consolidation!
            if main_c is not None and len(add_cs) == 0:
                # CASE A — Single predominant flower color (e.g., Red Kalanchoe -> ONLY Red!)
                mc_id = main_c["class_id"]
                info = self.mapping.get_class_info(mc_id)
                is_aux_white = bool(info.get("always_uncertain", False))
                resolved["predicted_class_id"] = mc_id
                resolved["raw_top_class_id"] = mc_id
                resolved["predicted_flower_color"] = info["flower_color_label"]
                resolved["simulated_bean_condition"] = info["simulated_condition"]
                resolved["display_label"] = info["display_label"]
                resolved["ui_color"] = info["ui_color"]
                resolved["arrangement_type"] = "single_white" if is_aux_white else "single_chromatic"
                resolved["status"] = "white_uncertain" if is_aux_white else "reliable"
                resolved["is_reliable"] = not is_aux_white
                resolved["reliability_label"] = (
                    "White Flower — Experimental Auxiliary Category (Uncertain)"
                    if is_aux_white
                    else f"Verified Single-Color Flowers: {info['flower_color_label']} ({main_c['flower_count']})"
                )
                resolved["detected_categories"] = [main_c]
                unc_note = f" ({unc_cnt} additional ambiguous region(s) marked Uncertain.)" if unc_cnt > 0 else ""
                resolved["explanation"] = (
                    f"Flower-first analysis isolated {fc['total_flowers']} verified Kalanchoe flower cluster(s). "
                    f"Main flower color: {info['flower_color_label']} ({main_c['flower_count']} flower(s)); "
                    f"Additional colors: None.{unc_note}"
                )
            elif main_c is not None and len(add_cs) >= 1:
                # CASE B — Multiple genuinely distinct flower colors verified on the plant
                all_cards = [main_c] + list(add_cs)
                mx = self.mapping.mixed_colors_style
                resolved["arrangement_type"] = "mixed_colors"
                resolved["status"] = "mixed_reliable"
                resolved["is_reliable"] = True
                resolved["display_label"] = mx["display_label"]
                resolved["ui_color"] = mx["ui_color"]
                resolved["predicted_flower_color"] = " + ".join(
                    f"{c['flower_color_label']} ({c['flower_count']})" for c in all_cards
                )
                resolved["reliability_label"] = (
                    f"Multi-Color Plant: {fc['total_flowers']} Verified Flowers Across {len(all_cards)} Colors"
                )
                resolved["detected_categories"] = all_cards
                add_names = ", ".join(f"{c['flower_color_label']} ({c['flower_count']})" for c in add_cs)
                resolved["explanation"] = (
                    f"Flower-first analysis identified {fc['total_flowers']} verified Kalanchoe flowers. "
                    f"Main flower color: {main_c['flower_color_label']} ({main_c['flower_count']}); "
                    f"Additional flower colors: {add_names}."
                )
            elif fc["total_flowers"] > 0 and main_c is None:
                # CASE C — Verified flowers exist, but lighting/occlusion made color uncertain
                resolved["arrangement_type"] = "uncertain"
                resolved["status"] = "uncertain"
                resolved["is_reliable"] = False
                resolved["display_label"] = "Uncertain"
                resolved["predicted_flower_color"] = "Uncertain"
                resolved["reliability_label"] = f"Uncertain Color ({unc_cnt} flower(s) could not be reliably colored)"
                resolved["detected_categories"] = []
                resolved["explanation"] = (
                    f"Detected {unc_cnt} flower region(s), but lighting, blur, or occlusion prevented reliable color identification."
                )
            else:
                # Fallback if global ROI detected a close-up flower but watershed returned 0 sub-boxes
                det_cats = resolved.get("detected_categories", [])
                if det_cats:
                    top_card = det_cats[0]
                    color_summary = {
                        "main_flower_color": {**top_card, "flower_count": 1, "share_pct": 100.0},
                        "additional_flower_colors": [
                            {**c, "flower_count": 1} for c in det_cats[1:]
                        ],
                        "uncertain_flower_count": 0,
                        "is_single_color": len(det_cats) == 1,
                        "summary_text": (
                            f"Main flower color: {top_card['flower_color_label']} | Additional colors: "
                            + (", ".join(c["flower_color_label"] for c in det_cats[1:]) if len(det_cats) > 1 else "None")
                        ),
                    }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "filename": filename,
            "task_type": self.task_type,
            "arrangement_type": resolved.get("arrangement_type", "single_chromatic"),
            "image_dimensions": {"width": int(width), "height": int(height)},
            "status": resolved["status"],
            "is_reliable": resolved["is_reliable"],
            "reliability_label": resolved["reliability_label"],
            "predicted_class_id": resolved["predicted_class_id"],
            "raw_top_class_id": resolved["raw_top_class_id"],
            "predicted_flower_color": resolved["predicted_flower_color"],
            "simulated_bean_condition": resolved["simulated_bean_condition"],
            "display_label": resolved["display_label"],
            "confidence": round(top_conf, 6),
            "confidence_pct": round(top_conf * 100.0, 1),
            "detected_categories": resolved.get("detected_categories", []),
            "color_summary": color_summary,
            "flower_counting": flower_counting,
            "normalized_entropy": round(norm_entropy, 4),
            "ood_cosine_similarity": round(ood_sim, 4) if ood_sim is not None else None,
            "ood_threshold": round(ood_thresh, 4) if ood_thresh is not None else None,
            "explanation": resolved["explanation"],
            "uncertainty_reasons": resolved["uncertainty_reasons"],
            "ui_color": resolved["ui_color"],
            "probabilities": probabilities_list,
            "visual_check": visual_stats,
            "segmentation": {
                **seg.to_metadata(),
                "isolated_preview_data_url": _pil_to_data_url(seg.isolated_image) if seg.flower_detected else None,
                "overlay_preview_data_url": _pil_to_data_url(seg.overlay_image),
            },
            "model_meta": {
                "arch": self.arch,
                "task_type": self.task_type,
                "checkpoint_epoch": self.checkpoint_epoch,
                "trained_classes": self.classes,
                "device": str(self.device),
                "latency_ms": latency_ms,
            },
            "disclaimer": self.mapping.disclaimer,
        }

    def predict_bytes(self, image_bytes: bytes, filename: str = "upload.jpg") -> dict[str, Any]:
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                return self.predict_pil(img, filename=filename)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid or unsupported image file: {exc}") from exc

    def predict_path(self, image_path: str | Path) -> dict[str, Any]:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            return self.predict_pil(img, filename=path.name)
