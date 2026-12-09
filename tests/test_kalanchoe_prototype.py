"""Automated tests for Kalanchoe AI mapping, OOD rejection, staging queue, training, and FastAPI UI."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import torch

from app.kalanchoe_ui.server import create_app
from bean_disease.models import build_model, save_checkpoint
from kalanchoe_ai.annotations import (
    export_coco_json,
    save_yolo_annotation,
    summarize_yolo_annotations,
)
from kalanchoe_ai.augmentation import (
    apply_controlled_augmentation,
    load_augmentation_config,
)
from kalanchoe_ai.color_model import ColorAwareMobileNetV3, FloralColorDescriptor
from kalanchoe_ai.flower_detector import (
    DetectedFlower,
    consolidate_flower_colors,
    detect_and_count_flowers,
    render_annotated_flowers,
)
from kalanchoe_ai.flower_verifier import FlowerPresenceVerifier
from kalanchoe_ai.ingestion import (
    approve_staged_item,
    list_staged_items,
    reject_staged_item,
    stage_new_image,
)
from kalanchoe_ai.mapping import KalanchoeMapping
from kalanchoe_ai.ood import check_floral_visual_signal, extract_penultimate_embedding, fit_ood_statistics
from kalanchoe_ai.segmentation import segment_flower_roi

ROOT = Path(__file__).resolve().parents[1]
MAPPING_PATH = ROOT / "configs" / "kalanchoe_mapping.json"


def _make_textured_rgb_bytes(color_rgb: tuple[int, int, int], seed: int = 1, size: tuple[int, int] = (160, 160)) -> bytes:
    rng = np.random.default_rng(seed)
    base = np.zeros((size[1], size[0], 3), dtype=np.float32)
    # Green foliage border + textured colored floral center
    base[:, :, 0] = 35
    base[:, :, 1] = 115
    base[:, :, 2] = 35
    base[30:130, 30:130, 0] = color_rgb[0]
    base[30:130, 30:130, 1] = color_rgb[1]
    base[30:130, 30:130, 2] = color_rgb[2]
    noise = rng.normal(0, 18, size=base.shape)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_mapping_color_system_and_white_uncertain_rule() -> None:
    mapping = KalanchoeMapping.load(MAPPING_PATH)
    assert mapping.supported_class_ids() == ["pink_magenta", "yellow", "orange", "red", "white"]

    # Reliable yellow -> Early Stress (Yellow UI color)
    res_yellow = mapping.resolve_prediction(
        raw_class_id="yellow",
        confidence=0.92,
        normalized_entropy=0.15,
        ood_similarity=0.85,
        ood_threshold=0.50,
        is_flower_like=True,
    )
    assert res_yellow["is_reliable"] is True
    assert res_yellow["display_label"] == "Early Stress"
    assert res_yellow["ui_color"]["primary"] == "#EAB308"

    # White MUST ALWAYS resolve to Uncertain even at 99% confidence
    res_white = mapping.resolve_prediction(
        raw_class_id="white",
        confidence=0.99,
        normalized_entropy=0.02,
        ood_similarity=0.92,
        ood_threshold=0.50,
        is_flower_like=True,
    )
    assert res_white["is_reliable"] is False
    assert res_white["display_label"] == "Uncertain"
    assert res_white["ui_color"]["primary"] == "#64748B"

    # Unsupported / low OOD similarity -> Unsupported & Uncertain
    res_ood = mapping.resolve_prediction(
        raw_class_id="red",
        confidence=0.90,
        normalized_entropy=0.10,
        ood_similarity=0.20,
        ood_threshold=0.50,
        is_flower_like=True,
    )
    assert res_ood["status"] == "unsupported"
    assert res_ood["display_label"] == "Uncertain"


def test_multilabel_mixed_colors_and_white_auxiliary_resolution() -> None:
    mapping = KalanchoeMapping.load(MAPPING_PATH)
    thresholds = {c: 0.48 for c in mapping.supported_class_ids()}

    # White + Pink detected independently -> Mixed Colors with 2 separate cards
    mixed = mapping.resolve_multilabel_prediction(
        probs_by_class={
            "pink_magenta": 0.89,
            "white": 0.82,
            "yellow": 0.08,
            "orange": 0.06,
            "red": 0.11,
        },
        per_class_thresholds=thresholds,
        ood_similarity=0.80,
        ood_threshold=0.35,
        is_flower_like=True,
    )
    assert mixed["arrangement_type"] == "mixed_colors"
    assert mixed["display_label"] == "Mixed Colors"
    assert len(mixed["detected_categories"]) == 2
    det_ids = [c["class_id"] for c in mixed["detected_categories"]]
    assert det_ids == ["pink_magenta", "white"]
    assert mixed["detected_categories"][0]["display_label"] == "Healthy"
    assert mixed["detected_categories"][1]["display_label"] == "Uncertain"

    # Single pure White flower -> distinct visual category mapped to Uncertain (never Healthy/Stressed)
    white_only = mapping.resolve_multilabel_prediction(
        probs_by_class={
            "pink_magenta": 0.10,
            "white": 0.91,
            "yellow": 0.05,
            "orange": 0.04,
            "red": 0.03,
        },
        per_class_thresholds=thresholds,
        ood_similarity=0.78,
        ood_threshold=0.35,
        is_flower_like=True,
    )
    assert white_only["arrangement_type"] == "single_white"
    assert white_only["display_label"] == "Uncertain"
    assert white_only["is_reliable"] is False
    assert len(white_only["detected_categories"]) == 1
    assert white_only["detected_categories"][0]["class_id"] == "white"


def test_visual_plausibility_rejects_flat_and_blue_non_flowers() -> None:
    # Flat uniform gray image (blank screenshot) -> rejected
    blank = Image.fromarray(np.full((160, 160, 3), 128, dtype=np.uint8), mode="RGB")
    ok_blank, reason_blank, _ = check_floral_visual_signal(blank)
    assert ok_blank is False
    assert reason_blank != ""

    # Pure textured blue ocean/sky image -> rejected
    rng = np.random.default_rng(7)
    blue_arr = np.clip(
        np.stack([np.full((160, 160), 25), np.full((160, 160), 80), np.full((160, 160), 220)], axis=-1)
        + rng.normal(0, 15, size=(160, 160, 3)),
        0,
        255,
    ).astype(np.uint8)
    ok_blue, _, _ = check_floral_visual_signal(Image.fromarray(blue_arr, mode="RGB"))
    assert ok_blue is False

    # Textured yellow flower on green leaves -> accepted
    flower_bytes = _make_textured_rgb_bytes((235, 210, 20), seed=3)
    ok_flower, _, _ = check_floral_visual_signal(Image.open(io.BytesIO(flower_bytes)))
    assert ok_flower is True


def test_flower_segmentation_separates_blossom_from_pots_and_background() -> None:
    # 1. Empty smooth terracotta pot on neutral background -> no flower
    pot = np.full((240, 240, 3), 210, dtype=np.uint8)
    pot[135:230, 65:175] = [165, 95, 65]
    res_pot = segment_flower_roi(Image.fromarray(pot, mode="RGB"))
    assert res_pot.flower_detected is False

    # 2. Empty blue ceramic pot -> no flower
    bpot = np.full((240, 240, 3), 235, dtype=np.uint8)
    bpot[120:230, 50:190] = [30, 85, 195]
    res_bpot = segment_flower_roi(Image.fromarray(bpot, mode="RGB"))
    assert res_bpot.flower_detected is False

    # 3. Yellow flower cluster above green leaves and a terracotta pot -> isolates ONLY upper flower
    rng = np.random.default_rng(99)
    scene = np.full((240, 240, 3), 235, dtype=np.float32)  # white wall background
    scene[160:235, 70:170] = [165, 95, 65]  # smooth terracotta pot at bottom
    scene[110:165, 60:180] = [40, 125, 45]  # green leaves in middle
    scene[25:105, 75:165] = [245, 215, 25]  # yellow flower cluster at top
    scene[25:105, 75:165] += rng.normal(0, 28, size=(80, 90, 3))  # petal texture
    scene_img = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8), mode="RGB")

    res_scene = segment_flower_roi(scene_img)
    assert res_scene.flower_detected is True
    assert res_scene.mode == "chromatic_floral"
    assert res_scene.bbox is not None
    # Bounding box bottom should stay above the terracotta pot bottom (y=235)
    assert res_scene.bbox[3] < 165
    assert res_scene.background_suppressed_ratio > 0.55


def test_safe_staging_and_review_workflow(tmp_path: Path) -> None:
    mapping = KalanchoeMapping.load(MAPPING_PATH)
    staging_dir = tmp_path / "staging"
    dataset_dir = tmp_path / "dataset"
    meta_csv = tmp_path / "metadata.csv"

    img_bytes = _make_textured_rgb_bytes((230, 50, 120), seed=10)
    staged = stage_new_image(
        image_bytes=img_bytes,
        original_filename="new_pink.jpg",
        proposed_label="pink_magenta",
        mapping=mapping,
        staging_dir=staging_dir,
        dataset_dir=dataset_dir,
        author="GEPIT Tester",
    )
    assert staged["review_status"] == "pending_review"
    # Confirm NOT yet in dataset/
    assert not (dataset_dir / "pink_magenta").exists()

    # Approve and verify promotion + metadata.csv logging
    approved = approve_staged_item(
        item_id=staged["item_id"],
        staging_dir=staging_dir,
        dataset_dir=dataset_dir,
        metadata_csv=meta_csv,
        mapping=mapping,
    )
    assert approved["review_status"] == "approved"
    assert Path(approved["dataset_path"]).exists()
    assert meta_csv.exists()

    # Test reject flow on another image
    img2 = _make_textured_rgb_bytes((240, 130, 20), seed=11)
    staged2 = stage_new_image(
        image_bytes=img2,
        original_filename="blurry_orange.jpg",
        proposed_label="orange",
        mapping=mapping,
        staging_dir=staging_dir,
        dataset_dir=dataset_dir,
    )
    rejected = reject_staged_item(staged2["item_id"], reason="Out of focus", staging_dir=staging_dir)
    assert rejected["review_status"] == "rejected"
    assert not Path(staged2["staged_path"]).exists()
    # Test multi-label staging (pink_magenta + white -> mixed_colors folder)
    img_mix = _make_textured_rgb_bytes((240, 235, 240), seed=12)
    staged_mix = stage_new_image(
        image_bytes=img_mix,
        original_filename="pink_and_white.jpg",
        proposed_label="pink_magenta|white",
        mapping=mapping,
        staging_dir=staging_dir,
        dataset_dir=dataset_dir,
    )
    assert staged_mix["proposed_labels"] == ["pink_magenta", "white"]
    app_mix = approve_staged_item(
        item_id=staged_mix["item_id"],
        staging_dir=staging_dir,
        dataset_dir=dataset_dir,
        metadata_csv=meta_csv,
        mapping=mapping,
    )
    assert app_mix["verified_label"] == "mixed_colors"
    assert app_mix["verified_labels"] == ["pink_magenta", "white"]
    assert len(list_staged_items(staging_dir)) == 3


def test_color_aware_model_and_cielab_descriptor() -> None:
    classes = ["pink_magenta", "yellow", "orange", "red", "white"]
    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False)
    assert isinstance(model, ColorAwareMobileNetV3)
    model.eval()

    # Verify FloralColorDescriptor distinguishes white (low chroma, high L*) from pink/magenta (high a*, high chroma)
    desc = FloralColorDescriptor()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    white_rgb = torch.full((1, 3, 64, 64), 0.92)
    pink_rgb = torch.cat([
        torch.full((1, 1, 64, 64), 0.90),
        torch.full((1, 1, 64, 64), 0.22),
        torch.full((1, 1, 64, 64), 0.62),
    ], dim=1)
    batch = torch.cat([(white_rgb - mean) / std, (pink_rgb - mean) / std], dim=0)

    color_feats = desc(batch)
    assert color_feats.shape == (2, 32)
    # Descriptor vectors for white and pink must differ strongly
    assert float((color_feats[0] - color_feats[1]).abs().mean()) > 0.08

    # Forward pass & 576-D OOD visual embedding
    with torch.no_grad():
        logits = model(batch)
        embs = extract_penultimate_embedding(model, batch, "color_aware_mobilenet_v3_small")
    assert logits.shape == (2, 5)
    assert embs.shape == (2, 576)


def test_individual_flower_detection_counting_and_annotation() -> None:
    mapping = KalanchoeMapping.load(MAPPING_PATH)
    classes = ["pink_magenta", "yellow", "orange", "red", "white"]

    # Build synthetic scene: dark green foliage + 2 white flowers + 2 pink flowers + 1 yellow flower + terracotta pot
    rng = np.random.default_rng(123)
    scene = np.full((320, 420, 3), 230, dtype=np.float32)  # bright background
    scene[250:320, 120:300] = [165, 95, 65]  # smooth terracotta pot at bottom
    scene[35:255, 25:395] = [38, 118, 42]    # green foliage bed

    def _paint_flower(cx: int, cy: int, rad: int, rgb: tuple[int, int, int]) -> None:
        yy, xx = np.ogrid[:320, :420]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2
        patch = np.array(rgb, dtype=np.float32) + rng.normal(0, 16, size=(320, 420, 3))
        scene[mask] = patch[mask]

    _paint_flower(95, 105, 32, (242, 240, 236))   # White #1
    _paint_flower(205, 100, 32, (240, 238, 234))  # White #2
    _paint_flower(320, 110, 32, (230, 55, 145))   # Pink #1
    _paint_flower(145, 195, 32, (225, 60, 150))   # Pink #2
    _paint_flower(280, 195, 32, (245, 215, 25))   # Yellow #1
    img = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8), mode="RGB")

    # Deterministic dummy classifier returning exact color logits from crop mean RGB
    class _DummyColorNet(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            rgb = (x * std + mean).clamp(0, 1)
            # Average center 40% of crop
            h, w = rgb.shape[2], rgb.shape[3]
            center = rgb[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean(dim=(2, 3))
            logits = torch.full((x.shape[0], 5), -3.0, device=x.device)
            for i in range(x.shape[0]):
                r, g, b = float(center[i, 0]), float(center[i, 1]), float(center[i, 2])
                if r > 0.72 and g > 0.72 and b > 0.70:
                    logits[i, 4] = 3.0  # white
                elif r > 0.65 and g > 0.60 and b < 0.45:
                    logits[i, 1] = 3.0  # yellow
                elif r > 0.60 and b > 0.40:
                    logits[i, 0] = 3.0  # pink_magenta
                else:
                    logits[i, 3] = 3.0  # red
            return logits

    from bean_disease.config import ExperimentConfig
    from bean_disease.data.transforms import build_eval_transform

    res = detect_and_count_flowers(
        img=img,
        model=_DummyColorNet(),
        transform=build_eval_transform(ExperimentConfig(img_size=160)),
        classes=classes,
        mapping=mapping,
        device=torch.device("cpu"),
        task_type="multilabel",
        min_flower_conf=0.35,
    )
    assert res["total_flowers"] >= 4
    assert res["counts_by_category"]["white"] >= 1
    assert res["counts_by_category"]["pink_magenta"] >= 1
    assert res["counts_by_category"]["yellow"] >= 1
    assert res["annotated_image"].size == img.size
    # Ensure no detection box extends into the bottom terracotta pot (y > 265)
    assert all(d["bbox"][3] <= 265 for d in res["detections"])


def test_flower_presence_verifier_and_intelligent_color_consolidation() -> None:
    mapping = KalanchoeMapping.load(MAPPING_PATH)
    verifier = FlowerPresenceVerifier(pretrained=False)
    verifier.eval()
    with torch.no_grad():
        logits = verifier(torch.randn(2, 3, 128, 128))
    assert logits.shape == (2,)

    red_info = mapping.get_class_info("red")
    orange_info = mapping.get_class_info("orange")
    white_info = mapping.get_class_info("white")
    pink_info = mapping.get_class_info("pink_magenta")

    # Case A: Dominant RED plant with 1 warm-lit orange flicker (red prob close, reddish a*) -> consolidated to RED!
    dets_red_warm = [
        DetectedFlower(
            flower_id=1, bbox=(50, 50, 150, 150), class_id="red",
            flower_color_label=red_info["flower_color_label"],
            simulated_bean_condition=red_info["simulated_condition"],
            display_label=red_info["display_label"],
            confidence=0.92, confidence_pct=92.0, flower_verifier_prob=0.96,
            area_ratio=0.14, source_mask_hint="red", ui_color=red_info["ui_color"],
            petal_lab={"L": 42.0, "a": 54.0, "b": 28.0, "C": 60.8},
            all_color_probs={"red": 0.92, "orange": 0.15, "yellow": 0.02, "pink_magenta": 0.04, "white": 0.01},
        ),
        DetectedFlower(
            flower_id=2, bbox=(155, 60, 220, 130), class_id="orange",
            flower_color_label=orange_info["flower_color_label"],
            simulated_bean_condition=orange_info["simulated_condition"],
            display_label=orange_info["display_label"],
            confidence=0.62, confidence_pct=62.0, flower_verifier_prob=0.88,
            area_ratio=0.04, source_mask_hint="orange", ui_color=orange_info["ui_color"],
            petal_lab={"L": 50.0, "a": 38.0, "b": 34.0, "C": 51.0},
            all_color_probs={"red": 0.44, "orange": 0.62, "yellow": 0.08, "pink_magenta": 0.03, "white": 0.01},
        ),
    ]
    _, counts_a, summary_a = consolidate_flower_colors(dets_red_warm, mapping)
    assert summary_a["is_single_color"] is True
    assert summary_a["main_flower_color"]["class_id"] == "red"
    assert summary_a["additional_flower_colors"] == []
    assert counts_a["red"] == 2
    assert counts_a["orange"] == 0

    # Case B: Genuine White + Pink multi-color arrangement -> BOTH preserved cleanly!
    dets_multi = [
        DetectedFlower(
            flower_id=1, bbox=(30, 30, 120, 120), class_id="white",
            flower_color_label=white_info["flower_color_label"],
            simulated_bean_condition=white_info["simulated_condition"],
            display_label=white_info["display_label"],
            confidence=0.94, confidence_pct=94.0, flower_verifier_prob=0.95,
            area_ratio=0.10, source_mask_hint="white", ui_color=white_info["ui_color"],
            petal_lab={"L": 80.0, "a": 0.5, "b": 6.0, "C": 6.1},
            all_color_probs={"white": 0.94, "pink_magenta": 0.05, "red": 0.02, "orange": 0.01, "yellow": 0.04},
        ),
        DetectedFlower(
            flower_id=2, bbox=(150, 30, 240, 120), class_id="pink_magenta",
            flower_color_label=pink_info["flower_color_label"],
            simulated_bean_condition=pink_info["simulated_condition"],
            display_label=pink_info["display_label"],
            confidence=0.91, confidence_pct=91.0, flower_verifier_prob=0.94,
            area_ratio=0.09, source_mask_hint="pink_magenta", ui_color=pink_info["ui_color"],
            petal_lab={"L": 54.0, "a": 48.0, "b": -12.0, "C": 49.5},
            all_color_probs={"white": 0.04, "pink_magenta": 0.91, "red": 0.08, "orange": 0.02, "yellow": 0.01},
        ),
    ]
    _, counts_b, summary_b = consolidate_flower_colors(dets_multi, mapping)
    assert summary_b["is_single_color"] is False
    assert summary_b["main_flower_color"]["class_id"] == "white"
    assert [c["class_id"] for c in summary_b["additional_flower_colors"]] == ["pink_magenta"]
    assert counts_b["white"] == 1 and counts_b["pink_magenta"] == 1
    assert summary_b["overall_analysis_confidence_pct"] > 80.0
    assert summary_b["uncertain_or_obscured_count"] == 0


def test_color_preserving_augmentation_reproducibility() -> None:
    cfg = load_augmentation_config(ROOT / "configs" / "kalanchoe_augmentation.yaml")
    white_bytes = _make_textured_rgb_bytes((240, 240, 236), seed=88, size=(180, 180))
    pink_bytes = _make_textured_rgb_bytes((228, 60, 148), seed=89, size=(180, 180))
    white_img = Image.open(io.BytesIO(white_bytes))
    pink_img = Image.open(io.BytesIO(pink_bytes))

    aug_w1, ops_w1, ok_w1, _ = apply_controlled_augmentation(white_img, "white", cfg, seed=12345)
    aug_w2, ops_w2, _, _ = apply_controlled_augmentation(white_img, "white", cfg, seed=12345)
    assert ops_w1 == ops_w2
    assert np.array_equal(np.asarray(aug_w1), np.asarray(aug_w2))
    assert ok_w1 is True
    assert len(ops_w1) >= 4

    aug_p, ops_p, ok_p, _ = apply_controlled_augmentation(pink_img, "pink_magenta", cfg, seed=54321)
    assert aug_p.size == pink_img.size
    assert ok_p is True
    assert len(ops_p) >= 4


def test_yolo_and_coco_annotation_workflow(tmp_path: Path) -> None:
    yolo_root = tmp_path / "yolo_dataset"
    src_img = tmp_path / "mixed_garden.jpg"
    src_img.write_bytes(_make_textured_rgb_bytes((235, 65, 145), seed=77, size=(200, 160)))
    boxes = [
        {"class_id": "white", "bbox": [10, 20, 70, 80]},
        {"class_id": "pink_magenta", "bbox": [100, 30, 180, 130]},
    ]
    saved = save_yolo_annotation(
        image_path=src_img,
        boxes=boxes,
        split="train",
        yolo_root=yolo_root,
    )
    assert saved["num_boxes"] == 2
    assert Path(saved["image_path"]).exists()
    assert Path(saved["label_path"]).exists()
    assert (yolo_root / "data.yaml").exists()

    coco_out = export_coco_json(yolo_root=yolo_root)
    assert coco_out.exists()

    summary = summarize_yolo_annotations(yolo_root=yolo_root)
    assert summary["annotated_images_total"] == 1
    assert summary["annotated_boxes_total"] == 2
    assert summary["annotated_boxes_by_class"]["white"] == 1
    assert summary["annotated_boxes_by_class"]["pink_magenta"] == 1
    assert summary["ready_for_supervised_yolo_training"] is False


def test_fastapi_ui_endpoints_and_unsupported_rejection(tmp_path: Path) -> None:
    # Build a lightweight valid ColorAwareMobileNetV3 checkpoint with OOD stats in tmp_path
    classes = ["pink_magenta", "yellow", "orange", "red", "white"]
    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False)
    rng = np.random.default_rng(42)
    fake_emb = rng.normal(size=(25, 576)).astype(np.float32)
    fake_emb /= np.linalg.norm(fake_emb, axis=1, keepdims=True)
    fake_labels = np.array([i % len(classes) for i in range(25)])
    ood_stats = fit_ood_statistics(fake_emb, fake_labels, classes)

    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(
        ckpt_path,
        {
            "arch": "color_aware_mobilenet_v3_small",
            "task_type": "multilabel",
            "state_dict": model.state_dict(),
            "classes": classes,
            "class_thresholds": {c: 0.48 for c in classes},
            "epoch": 5,
            "ood_stats": ood_stats,
            "use_flower_roi": True,
        },
    )

    app = create_app(
        checkpoint_path=ckpt_path,
        mapping_path=MAPPING_PATH,
        data_root=tmp_path / "dataset",
        staging_dir=tmp_path / "staging",
        metadata_csv=tmp_path / "metadata.csv",
        eval_report_path=tmp_path / "eval.json",
        yolo_root=tmp_path / "yolo_dataset",
    )
    async def _run_api_checks() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Main UI loads
            r_home = await client.get("/")
            assert r_home.status_code == 200
            assert "KalanchAI" in r_home.text
            assert "Kalanchoe AI" not in r_home.text

            # 2. Status endpoint returns full color legend + YOLO readiness metadata
            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            st = r_status.json()
            assert st["model_loaded"] is True
            assert st["task_type"] == "multilabel"
            assert len(st["legend"]) == 6
            assert st["yolo_annotations"]["annotated_images_total"] == 0

            # 3. Predict valid floral image -> includes multi-label probs + flower_counting payload
            flower_bytes = _make_textured_rgb_bytes((220, 40, 40), seed=21)
            r_pred = await client.post("/api/predict", files={"file": ("red_flower.jpg", flower_bytes, "image/jpeg")})
            assert r_pred.status_code == 200
            pred = r_pred.json()
            assert pred["task_type"] == "multilabel"
            assert len(pred["probabilities"]) == 5
            assert all(0.0 <= p["probability"] <= 1.0 for p in pred["probabilities"])
            assert pred["segmentation"]["flower_detected"] is True
            assert pred["segmentation"]["isolated_preview_data_url"].startswith("data:image/jpeg;base64,")
            assert "flower_counting" in pred
            assert "counts_by_category" in pred["flower_counting"]
            assert "total_flowers" in pred["flower_counting"]
            assert "color_summary" in pred
            assert "main_flower_color" in pred["color_summary"]
            assert "additional_flower_colors" in pred["color_summary"]

            # 4. Save YOLO/COCO bounding box annotation via API
            import json as _json
            r_yolo = await client.post(
                "/api/yolo/annotate",
                files={"file": ("red_flower.jpg", flower_bytes, "image/jpeg")},
                data={
                    "boxes_json": _json.dumps([{"class_id": "red", "bbox": [30, 30, 130, 130]}]),
                    "split": "train",
                },
            )
            assert r_yolo.status_code == 200
            assert r_yolo.json()["num_boxes"] == 1
            r_ystat = await client.get("/api/yolo/status")
            assert r_ystat.status_code == 200
            assert r_ystat.json()["annotated_images_total"] == 1

            # 5. Predict unsupported blank image -> flagged as unsupported/Uncertain
            blank_buf = io.BytesIO()
            Image.fromarray(np.full((160, 160, 3), 240, dtype=np.uint8), mode="RGB").save(blank_buf, format="PNG")
            r_bad = await client.post("/api/predict", files={"file": ("blank.png", blank_buf.getvalue(), "image/png")})
            assert r_bad.status_code == 200
            bad = r_bad.json()
            assert bad["status"] == "unsupported"
            assert bad["display_label"] == "Uncertain"
            assert bad["is_reliable"] is False

            # 6. Stage & approve new photo via API
            r_stage = await client.post(
                "/api/staging/submit",
                files={"file": ("new_yellow.jpg", _make_textured_rgb_bytes((240, 215, 25), seed=33), "image/jpeg")},
                data={"proposed_label": "yellow", "author": "Fair Demo", "source_note": "Bench test"},
            )
            assert r_stage.status_code == 200
            item_id = r_stage.json()["item_id"]
            r_app = await client.post(f"/api/staging/{item_id}/approve")
            assert r_app.status_code == 200
            assert r_app.json()["review_status"] == "approved"

    asyncio.run(_run_api_checks())
