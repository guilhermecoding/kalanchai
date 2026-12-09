"""Configurable color-to-simulated-bean-state mapping and multi-label resolution system."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CANONICAL_COLOR_ORDER = ["pink_magenta", "yellow", "orange", "red", "white"]


class KalanchoeMapping:
    """Loads and resolves the configurable flower-color -> simulated bean state mapping."""

    def __init__(self, payload: dict[str, Any], source_path: Path | None = None) -> None:
        self.payload = payload
        self.source_path = source_path
        self.classes: dict[str, dict[str, Any]] = dict(payload["classes"])
        self.thresholds: dict[str, float] = {
            k: float(v) for k, v in payload.get("thresholds", {}).items()
        }
        self.mixed_colors_style: dict[str, Any] = dict(
            payload.get(
                "mixed_colors_style",
                {
                    "flower_color_label": "Mixed Colors",
                    "simulated_condition": "Multiple simulated visual states present",
                    "display_label": "Mixed Colors",
                    "short_explanation": "Multiple flower color categories detected independently in the same photograph.",
                    "ui_color": {
                        "primary": "#0F766E",
                        "soft_bg": "#F0FDFA",
                        "border": "#5EEAD4",
                        "text": "#115E59",
                    },
                },
            )
        )
        self.unsupported_fallback: dict[str, Any] = dict(payload["unsupported_fallback"])
        self.disclaimer: str = str(payload.get("disclaimer", ""))

    @classmethod
    def load(cls, path: str | Path = "configs/kalanchoe_mapping.json") -> KalanchoeMapping:
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Mapping configuration not found: {src}")
        return cls(json.loads(src.read_text(encoding="utf-8")), source_path=src)

    def supported_class_ids(self) -> list[str]:
        ordered = [c for c in CANONICAL_COLOR_ORDER if c in self.classes]
        extras = [c for c in self.classes if c not in ordered]
        return ordered + extras

    def get_class_info(self, class_id: str) -> dict[str, Any]:
        if class_id not in self.classes:
            return dict(self.unsupported_fallback)
        return dict(self.classes[class_id])

    def legend_items(self) -> list[dict[str, Any]]:
        """Return ordered legend metadata for the UI color coding system (including Mixed Colors)."""
        items: list[dict[str, Any]] = []
        for cid in self.supported_class_ids():
            info = self.classes[cid]
            items.append(
                {
                    "class_id": cid,
                    "flower_color_label": info["flower_color_label"],
                    "simulated_condition": info["simulated_condition"],
                    "display_label": info["display_label"],
                    "always_uncertain": bool(info.get("always_uncertain", False)),
                    "ui_color": info["ui_color"],
                }
            )
        items.append(
            {
                "class_id": "mixed_colors",
                "flower_color_label": self.mixed_colors_style["flower_color_label"],
                "simulated_condition": self.mixed_colors_style["simulated_condition"],
                "display_label": self.mixed_colors_style["display_label"],
                "always_uncertain": False,
                "ui_color": self.mixed_colors_style["ui_color"],
            }
        )
        return items

    def resolve_prediction(
        self,
        raw_class_id: str,
        confidence: float,
        normalized_entropy: float,
        ood_similarity: float | None,
        ood_threshold: float | None = None,
        is_flower_like: bool = True,
        floral_reason: str = "",
    ) -> dict[str, Any]:
        """Single-label backward-compatible resolution."""
        min_conf = float(self.thresholds.get("min_confidence", 0.55))
        max_ent = float(self.thresholds.get("max_normalized_entropy", 0.80))
        sim_thresh = (
            float(ood_threshold)
            if ood_threshold is not None
            else float(self.thresholds.get("min_ood_cosine_similarity", 0.45))
        )

        uncertainty_reasons: list[str] = []
        is_unsupported = False

        if not is_flower_like:
            is_unsupported = True
            uncertainty_reasons.append(
                floral_reason
                or "Visual features do not resemble supported Kalanchoe blossfeldiana flower categories."
            )
        if ood_similarity is not None and ood_similarity < sim_thresh:
            is_unsupported = True
            uncertainty_reasons.append(
                f"Low feature similarity to known Kalanchoe specimens ({ood_similarity:.2f} < {sim_thresh:.2f})."
            )
        if confidence < min_conf:
            uncertainty_reasons.append(
                f"Model confidence ({confidence * 100:.1f}%) is below the reliability threshold ({min_conf * 100:.0f}%)."
            )
        if normalized_entropy > max_ent:
            uncertainty_reasons.append(
                f"High predictive uncertainty across classes (normalized entropy {normalized_entropy:.2f} > {max_ent:.2f})."
            )

        class_info = self.get_class_info(raw_class_id)
        is_white_auxiliary = bool(class_info.get("always_uncertain", False))
        if is_white_auxiliary:
            uncertainty_reasons.append(
                "White flowers are explicitly mapped to the auxiliary 'Uncertain' category rather than Healthy or Stressed."
            )

        if is_unsupported:
            fb = self.unsupported_fallback
            return {
                "arrangement_type": "unsupported",
                "status": "unsupported",
                "is_reliable": False,
                "reliability_label": "Unsupported / Uncertain Input",
                "predicted_class_id": "unsupported",
                "raw_top_class_id": raw_class_id,
                "predicted_flower_color": fb["flower_color_label"],
                "simulated_bean_condition": fb["simulated_condition"],
                "display_label": fb["display_label"],
                "explanation": fb["short_explanation"],
                "ui_color": fb["ui_color"],
                "uncertainty_reasons": uncertainty_reasons,
                "detected_categories": [],
            }

        is_reliable = (len(uncertainty_reasons) == 0) and (not is_white_auxiliary)
        cat_card = {
            "class_id": raw_class_id,
            "flower_color_label": class_info["flower_color_label"],
            "simulated_bean_condition": class_info["simulated_condition"],
            "display_label": class_info["display_label"],
            "confidence": round(float(confidence), 6),
            "confidence_pct": round(float(confidence) * 100.0, 1),
            "threshold": min_conf,
            "is_auxiliary_uncertain": is_white_auxiliary,
            "ui_color": class_info["ui_color"],
            "explanation": class_info["short_explanation"],
        }

        if not is_reliable:
            fb_color = self.unsupported_fallback["ui_color"]
            return {
                "arrangement_type": "single_white" if is_white_auxiliary else "uncertain",
                "status": "uncertain",
                "is_reliable": False,
                "reliability_label": "Uncertain — Manual Verification Recommended",
                "predicted_class_id": raw_class_id,
                "raw_top_class_id": raw_class_id,
                "predicted_flower_color": class_info["flower_color_label"],
                "simulated_bean_condition": "Unclassified / insufficient visual evidence",
                "display_label": "Uncertain",
                "explanation": (
                    class_info["short_explanation"]
                    if is_white_auxiliary
                    else (
                        f"Closest visual category is {class_info['flower_color_label']}, "
                        "but model certainty is below the reliability threshold."
                    )
                ),
                "ui_color": fb_color,
                "uncertainty_reasons": uncertainty_reasons,
                "detected_categories": [cat_card] if is_white_auxiliary else [],
            }

        return {
            "arrangement_type": "single_chromatic",
            "status": "reliable",
            "is_reliable": True,
            "reliability_label": "Reliable Prediction",
            "predicted_class_id": raw_class_id,
            "raw_top_class_id": raw_class_id,
            "predicted_flower_color": class_info["flower_color_label"],
            "simulated_bean_condition": class_info["simulated_condition"],
            "display_label": class_info["display_label"],
            "explanation": class_info["short_explanation"],
            "ui_color": class_info["ui_color"],
            "uncertainty_reasons": [],
            "detected_categories": [cat_card],
        }

    def resolve_multilabel_prediction(
        self,
        probs_by_class: dict[str, float],
        per_class_thresholds: dict[str, float] | None,
        ood_similarity: float | None,
        ood_threshold: float | None = None,
        is_flower_like: bool = True,
        floral_reason: str = "",
    ) -> dict[str, Any]:
        """Resolve independent multi-label sigmoid probabilities into 0, 1, or N detected flower categories."""
        default_thresh = float(self.thresholds.get("multilabel_default_threshold", 0.48))
        sim_thresh = (
            float(ood_threshold)
            if ood_threshold is not None
            else float(self.thresholds.get("min_ood_cosine_similarity", 0.35))
        )

        ranked = sorted(probs_by_class.items(), key=lambda kv: kv[1], reverse=True)
        raw_top_class, raw_top_conf = ranked[0] if ranked else ("unsupported", 0.0)

        uncertainty_reasons: list[str] = []
        is_unsupported = False

        if not is_flower_like:
            is_unsupported = True
            uncertainty_reasons.append(
                floral_reason
                or "Visual features do not resemble supported Kalanchoe blossfeldiana flower categories."
            )
        if ood_similarity is not None and ood_similarity < sim_thresh:
            is_unsupported = True
            uncertainty_reasons.append(
                f"Low feature similarity to known Kalanchoe specimens ({ood_similarity:.2f} < {sim_thresh:.2f})."
            )

        if is_unsupported:
            fb = self.unsupported_fallback
            return {
                "arrangement_type": "unsupported",
                "status": "unsupported",
                "is_reliable": False,
                "reliability_label": "Unsupported / Uncertain Input",
                "predicted_class_id": "unsupported",
                "raw_top_class_id": raw_top_class,
                "predicted_flower_color": fb["flower_color_label"],
                "simulated_bean_condition": fb["simulated_condition"],
                "display_label": fb["display_label"],
                "explanation": fb["short_explanation"],
                "ui_color": fb["ui_color"],
                "uncertainty_reasons": uncertainty_reasons,
                "detected_categories": [],
            }

        detected_categories: list[dict[str, Any]] = []
        for cid, prob in ranked:
            thresh = float((per_class_thresholds or {}).get(cid, default_thresh))
            if prob >= thresh:
                info = self.get_class_info(cid)
                is_aux = bool(info.get("always_uncertain", False))
                detected_categories.append(
                    {
                        "class_id": cid,
                        "flower_color_label": info["flower_color_label"],
                        "simulated_bean_condition": info["simulated_condition"],
                        "display_label": info["display_label"],
                        "confidence": round(float(prob), 6),
                        "confidence_pct": round(float(prob) * 100.0, 1),
                        "threshold": round(thresh, 4),
                        "is_auxiliary_uncertain": is_aux,
                        "ui_color": info["ui_color"],
                        "explanation": info["short_explanation"],
                    }
                )

        # Case A: No category passed its independent sigmoid threshold -> Uncertain
        if len(detected_categories) == 0:
            top_info = self.get_class_info(raw_top_class)
            top_thresh = float((per_class_thresholds or {}).get(raw_top_class, default_thresh))
            uncertainty_reasons.append(
                f"No flower color exceeded its detection threshold (highest: {top_info['flower_color_label']} "
                f"at {raw_top_conf * 100:.1f}% vs threshold {top_thresh * 100:.0f}%)."
            )
            fb = self.unsupported_fallback
            return {
                "arrangement_type": "uncertain",
                "status": "uncertain",
                "is_reliable": False,
                "reliability_label": "Uncertain — Manual Verification Recommended",
                "predicted_class_id": raw_top_class,
                "raw_top_class_id": raw_top_class,
                "predicted_flower_color": f"{top_info['flower_color_label']} (Low Confidence)",
                "simulated_bean_condition": "Unclassified / insufficient visual evidence",
                "display_label": "Uncertain",
                "explanation": (
                    f"Closest visual category is {top_info['flower_color_label']} ({raw_top_conf * 100:.1f}%), "
                    "but certainty is below the detection threshold."
                ),
                "ui_color": fb["ui_color"],
                "uncertainty_reasons": uncertainty_reasons,
                "detected_categories": [],
            }

        # Case B: Single flower category detected
        if len(detected_categories) == 1:
            cat = detected_categories[0]
            if cat["is_auxiliary_uncertain"]:
                uncertainty_reasons.append(
                    "White flowers are explicitly mapped to the auxiliary 'Uncertain' category rather than Healthy or Stressed."
                )
                return {
                    "arrangement_type": "single_white",
                    "status": "uncertain",
                    "is_reliable": False,
                    "reliability_label": "White Flower Detected — Auxiliary Uncertain Category",
                    "predicted_class_id": cat["class_id"],
                    "raw_top_class_id": cat["class_id"],
                    "predicted_flower_color": cat["flower_color_label"],
                    "simulated_bean_condition": cat["simulated_bean_condition"],
                    "display_label": "Uncertain",
                    "explanation": cat["explanation"],
                    "ui_color": cat["ui_color"],
                    "uncertainty_reasons": uncertainty_reasons,
                    "detected_categories": detected_categories,
                }
            return {
                "arrangement_type": "single_chromatic",
                "status": "reliable",
                "is_reliable": True,
                "reliability_label": "Reliable Single-Color Prediction",
                "predicted_class_id": cat["class_id"],
                "raw_top_class_id": cat["class_id"],
                "predicted_flower_color": cat["flower_color_label"],
                "simulated_bean_condition": cat["simulated_bean_condition"],
                "display_label": cat["display_label"],
                "explanation": cat["explanation"],
                "ui_color": cat["ui_color"],
                "uncertainty_reasons": [],
                "detected_categories": detected_categories,
            }

        # Case C: Mixed Colors — Multiple independent flower categories detected simultaneously!
        names_summary = " + ".join(c["flower_color_label"] for c in detected_categories)
        conditions_summary = " | ".join(
            f"{c['flower_color_label']} -> {c['display_label']} ({c['confidence_pct']}%)"
            for c in detected_categories
        )
        has_white = any(c["is_auxiliary_uncertain"] for c in detected_categories)
        if has_white:
            uncertainty_reasons.append(
                "This mixed arrangement includes White flowers, which are treated as an auxiliary Uncertain category."
            )

        mx = self.mixed_colors_style
        return {
            "arrangement_type": "mixed_colors",
            "status": "mixed_reliable",
            "is_reliable": True,
            "reliability_label": f"Mixed Arrangement Detected ({len(detected_categories)} Flower Categories)",
            "predicted_class_id": "mixed_colors",
            "raw_top_class_id": raw_top_class,
            "predicted_flower_color": names_summary,
            "simulated_bean_condition": conditions_summary,
            "display_label": mx["display_label"],
            "explanation": (
                f"Detected {len(detected_categories)} Kalanchoe flower categories independently in this photograph: "
                f"{conditions_summary}. Each category is presented separately below."
            ),
            "ui_color": mx["ui_color"],
            "uncertainty_reasons": uncertainty_reasons,
            "detected_categories": detected_categories,
        }
