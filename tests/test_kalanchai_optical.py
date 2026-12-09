"""Unit and API integration tests for the KalanchAI Optical Module and official rebranding."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
import sys

import httpx
import numpy as np
from PIL import Image, ImageFilter
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from app.kalanchoe_ui.server import create_app
from bean_disease.models.checkpoint import save_checkpoint
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.ood import fit_ood_statistics
from kalanchoe_ai.optical import (
    BrowserCameraFrameSource,
    FileUploadAcquisitionSource,
    HardwareCameraAdapter,
    OpticalPreprocessConfig,
    assess_optical_quality,
    calibrate_camera_intrinsics,
    calibrate_color_chart,
    calibrate_illumination_profile,
    calibrate_white_balance_neutral_card,
    hardware_compatibility_info,
    load_calibration_history,
    load_calibration_profile,
    preprocess_optical_image,
    reset_calibration_profile,
)


def _make_floral_scene(
    petal_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = (232, 232, 228),
    size: tuple[int, int] = (420, 420),
    seed: int = 11,
) -> Image.Image:
    """Create a realistic synthetic Kalanchoe blossom over green leaves and neutral background."""
    rng = np.random.default_rng(seed)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array(bg_rgb, dtype=np.float32)

    yy, xx = np.ogrid[:h, :w]
    # Green foliage ring below/around flower
    leaf_mask = ((xx - w * 0.5) ** 2 + (yy - h * 0.65) ** 2) < (min(w, h) * 0.34) ** 2
    arr[leaf_mask] = np.array([48.0, 118.0, 52.0], dtype=np.float32)

    # Textured blossom cluster in upper-center
    cx, cy = w * 0.5, h * 0.42
    r_main = min(w, h) * 0.24
    blossom_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r_main**2
    petal_tex = rng.normal(0.0, 14.0, size=(h, w, 3))
    arr[blossom_mask] = np.clip(np.array(petal_rgb, dtype=np.float32) + petal_tex[blossom_mask], 0, 255)
    # Add fine petal-edge detail
    rings = (np.sin(xx * 0.35) * np.cos(yy * 0.35)) * 18.0
    arr[blossom_mask] = np.clip(arr[blossom_mask] + rings[blossom_mask, None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _pil_to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_acquisition_preserves_untouched_original_and_hardware_honesty(tmp_path: Path) -> None:
    img = _make_floral_scene((235, 50, 140), seed=5)
    raw = _pil_to_jpeg_bytes(img)

    up_src = FileUploadAcquisitionSource()
    assert up_src.is_available() is True
    rgb_u, rec_u = up_src.acquire_bytes(raw, "pink_specimen.jpg", tmp_path)
    assert rec_u.source_type == "upload"
    assert rec_u.original_path.is_file()
    assert rec_u.original_path.read_bytes() == raw
    assert rgb_u.size == (420, 420)

    cam_src = BrowserCameraFrameSource()
    assert cam_src.is_available() is True
    _, rec_c = cam_src.acquire_bytes(raw, "cam_frame.jpg", tmp_path)
    assert rec_c.source_type == "camera"
    assert rec_c.original_path.read_bytes() == raw
    assert rec_c.session_id != rec_u.session_id

    # Honest hardware compatibility: no physical microscope/camera driver claimed connected
    hw_adapter = HardwareCameraAdapter()
    assert hw_adapter.is_available() is False
    info = hardware_compatibility_info()
    assert info["future_hardware_extension"]["status"] == "not_connected_or_tested"
    assert len(info["operational_sources"]) == 2


def test_optical_preprocessing_preserves_color_fidelity_and_aspect_ratio() -> None:
    # White, Pink/Magenta, Yellow, Orange, Red synthetic blossoms
    palette = {
        "white": (242, 241, 238),
        "pink_magenta": (228, 52, 146),
        "yellow": (245, 215, 32),
        "orange": (242, 128, 24),
        "red": (218, 34, 34),
    }
    cfg = OpticalPreprocessConfig(resize_max_side=512, white_balance=True, brightness_norm=True, contrast_enhance=True, denoise=True)

    for name, rgb in palette.items():
        orig = _make_floral_scene(rgb, size=(800, 600), seed=len(name) + 10)
        res = preprocess_optical_image(orig, cfg)
        assert res.original_dimensions == (800, 600)
        # Aspect ratio preserved (4:3 -> 512x384)
        assert res.processed_dimensions == (512, 384)
        assert len(res.operations_log) >= 5
        assert res.color_fidelity["color_preserved"] is True, f"Color fidelity failed for {name}: {res.color_fidelity}"


def test_optical_quality_assessment_distinguishes_good_vs_degraded() -> None:
    sharp_flower = _make_floral_scene((226, 40, 40), size=(640, 640), seed=31)
    q_good = assess_optical_quality(sharp_flower)
    assert q_good["status"] in {"suitable", "suitable_with_limitations"}
    assert q_good["metrics"]["width"] == 640
    assert q_good["metrics"]["flower_visible"] is True
    assert q_good["can_proceed"] is True

    # Severely blurred + dark + tiny image -> insufficient
    bad_img = sharp_flower.resize((120, 120), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=6))
    dark_bad = Image.fromarray((np.asarray(bad_img, dtype=np.float32) * 0.15).astype(np.uint8), mode="RGB")
    q_bad = assess_optical_quality(dark_bad)
    assert q_bad["status"] == "insufficient"
    assert q_bad["score_pct"] < 45
    assert len(q_bad["issues"]) >= 2
    assert len(q_bad["recommendations"]) >= 2


def test_kalanchai_optical_api_end_to_end(tmp_path: Path) -> None:
    classes = ["orange", "pink_magenta", "red", "white", "yellow"]
    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False)
    rng = np.random.default_rng(17)
    fake_emb = rng.normal(size=(25, 576)).astype(np.float32)
    fake_emb /= np.linalg.norm(fake_emb, axis=1, keepdims=True)
    ood_stats = fit_ood_statistics(fake_emb, np.array([i % len(classes) for i in range(25)]), classes)

    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(
        ckpt_path,
        {
            "arch": "color_aware_mobilenet_v3_small",
            "task_type": "multilabel",
            "state_dict": model.state_dict(),
            "classes": classes,
            "class_thresholds": {c: 0.48 for c in classes},
            "epoch": 2,
            "ood_stats": ood_stats,
            "use_flower_roi": True,
        },
    )

    app = create_app(
        checkpoint_path=ckpt_path,
        mapping_path=ROOT / "configs" / "kalanchoe_mapping.json",
        data_root=tmp_path / "dataset",
        staging_dir=tmp_path / "staging",
        metadata_csv=tmp_path / "metadata.csv",
        eval_report_path=tmp_path / "eval.json",
        yolo_root=tmp_path / "yolo",
        optical_sessions_dir=tmp_path / "optical_sessions",
        calibration_dir=tmp_path / "optical_calibration",
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Official KalanchAI rebranding on UI and /api/status
            r_home = await client.get("/")
            assert r_home.status_code == 200
            assert "KalanchAI" in r_home.text
            assert "Kalanchoe AI" not in r_home.text
            assert "Optical Module" in r_home.text
            assert 'id="btnLangSwitch"' in r_home.text

            for asset in ("/static/i18n/pt-BR.js", "/static/i18n/en-US.js", "/static/i18n/i18n.js"):
                r_asset = await client.get(asset)
                assert r_asset.status_code == 200, f"Failed to serve {asset}"

            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            st = r_status.json()
            assert st["app_title"] == "KalanchAI"
            assert "hardware_compatibility" in st

            # 2. Optical Hardware endpoint
            r_hw = await client.get("/api/optical/hardware")
            assert r_hw.status_code == 200
            assert r_hw.json()["future_hardware_extension"]["status"] == "not_connected_or_tested"

            # 3. Optical Prepare (camera source)
            raw_bytes = _pil_to_jpeg_bytes(_make_floral_scene((220, 38, 38), size=(560, 420), seed=7))
            r_prep = await client.post(
                "/api/optical/prepare",
                files={"file": ("cam_red.jpg", raw_bytes, "image/jpeg")},
                data={
                    "source_type": "camera",
                    "white_balance": "true",
                    "brightness_norm": "true",
                    "contrast_enhance": "true",
                    "denoise": "true",
                },
            )
            assert r_prep.status_code == 200
            prep = r_prep.json()
            sid = prep["session_id"]
            assert prep["acquisition"]["source_type"] == "camera"
            assert Path(prep["acquisition"]["original_path"]).read_bytes() == raw_bytes
            assert Path(prep["processed_path"]).is_file()
            assert prep["preprocessing"]["color_fidelity"]["color_preserved"] is True
            assert prep["quality"]["status"] in {"suitable", "suitable_with_limitations", "insufficient"}

            # 4. Optical Reprocess (toggle white_balance off on preserved original)
            r_re = await client.post(
                f"/api/optical/reprocess/{sid}",
                data={"white_balance": "false", "brightness_norm": "true", "contrast_enhance": "false", "denoise": "false"},
            )
            assert r_re.status_code == 200
            assert r_re.json()["status"] == "reprocessed"

            # 5. Forward Approved Optical Session -> KalanchAI Flower-First Analysis + Traceability
            r_an = await client.post(f"/api/optical/analyze/{sid}", data={"use_processed": "true"})
            assert r_an.status_code == 200
            an = r_an.json()
            assert "optical_context" in an
            assert an["optical_context"]["session_id"] == sid
            assert an["optical_context"]["source_type"] == "camera"
            assert "trace_record_path" in an["optical_context"]
            assert Path(an["optical_context"]["trace_record_path"]).is_file()
            assert "color_summary" in an
            assert "flower_counting" in an

            # 6. Verify persistent traceable analyses endpoint + Calibration API lifecycle
            r_tr = await client.get("/api/optical/analyses")
            assert r_tr.status_code == 200
            assert len(r_tr.json()["items"]) == 1

            r_cal0 = await client.get("/api/optical/calibration")
            assert r_cal0.status_code == 200
            assert r_cal0.json()["active_profile"]["overall_status"] == "uncalibrated"

            warm_card = _pil_to_jpeg_bytes(
                Image.fromarray(np.full((240, 320, 3), [220, 198, 174], dtype=np.uint8), mode="RGB")
            )
            r_wb = await client.post(
                "/api/optical/calibration/white-balance",
                files={"file": ("gray_card.jpg", warm_card, "image/jpeg")},
                data={"mode": "neutral_card"},
            )
            assert r_wb.status_code == 200
            assert r_wb.json()["active_profile"]["white_balance_color"]["calibrated"] is True
            assert r_wb.json()["active_profile"]["overall_status"] == "partially_calibrated"

            r_ill = await client.post(
                "/api/optical/calibration/illumination",
                files={"file": ("illum.jpg", warm_card, "image/jpeg")},
            )
            assert r_ill.status_code == 200
            assert r_ill.json()["active_profile"]["illumination"]["calibrated"] is True
            assert r_ill.json()["active_profile"]["overall_status"] == "calibrated"

            r_rst = await client.post("/api/optical/calibration/reset")
            assert r_rst.status_code == 200
            assert r_rst.json()["active_profile"]["overall_status"] == "uncalibrated"

    asyncio.run(_run())


def test_bilingual_i18n_completeness_and_parity() -> None:
    """Verify 100% key parity between pt-BR & en-US dictionaries and all HTML/JS i18n keys."""
    import re

    static_dir = ROOT / "app" / "kalanchoe_ui" / "static"
    pt_src = (static_dir / "i18n" / "pt-BR.js").read_text(encoding="utf-8")
    en_src = (static_dir / "i18n" / "en-US.js").read_text(encoding="utf-8")
    engine_src = (static_dir / "i18n" / "i18n.js").read_text(encoding="utf-8")
    html_src = (static_dir / "index.html").read_text(encoding="utf-8")
    js_src = (static_dir / "app.js").read_text(encoding="utf-8")

    # 1. Required default language, persistence, and exact button labels
    assert 'DEFAULT_LANG = "pt-BR"' in engine_src
    assert "localStorage" in engine_src
    assert "🇧🇷 Português" in pt_src
    assert "🇺🇸 English" in en_src
    assert 'id="btnLangSwitch"' in html_src

    # 2. Extract section.key pairs from both dictionaries
    def _extract_keys(source: str) -> set[str]:
        keys: set[str] = set()
        current_section: str | None = None
        for line in source.splitlines():
            sec_m = re.match(r"^\s{2}([a-zA-Z0-9_]+):\s*\{\s*$", line)
            if sec_m:
                current_section = sec_m.group(1)
                continue
            if re.match(r"^\s{2}\},?\s*$", line):
                current_section = None
                continue
            if current_section:
                key_m = re.match(r"^\s{4}([a-zA-Z0-9_]+):", line)
                if key_m:
                    keys.add(f"{current_section}.{key_m.group(1)}")
        return keys

    pt_keys = _extract_keys(pt_src)
    en_keys = _extract_keys(en_src)
    assert len(pt_keys) >= 180, f"Unexpectedly few i18n keys: {len(pt_keys)}"
    assert pt_keys == en_keys, (
        f"i18n key mismatch! Only in pt-BR: {sorted(pt_keys - en_keys)} | "
        f"Only in en-US: {sorted(en_keys - pt_keys)}"
    )

    # 3. Verify every data-i18n* attribute in index.html exists in both dictionaries
    html_refs = set(re.findall(r'data-i18n(?:-[a-z]+)?="([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)"', html_src))
    assert len(html_refs) >= 80
    missing_html = sorted(html_refs - pt_keys)
    assert not missing_html, f"Missing HTML i18n keys: {missing_html}"

    # 4. Verify every static t("section.key") reference in app.js exists in both dictionaries
    js_refs = set(re.findall(r'\bt\(\s*"([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)"', js_src))
    js_refs |= set(re.findall(r'"((?:optical|history)\.[a-zA-Z0-9_]+)"', js_src))
    missing_js = sorted(js_refs - pt_keys)
    assert not missing_js, f"Missing JS i18n keys: {missing_js}"


def test_optical_calibration_system_and_honest_rejection(tmp_path: Path) -> None:
    """Validate camera intrinsics, neutral card WB, 6-patch chart, illumination flat-field, and honest rejections."""
    # Starts strictly uncalibrated
    p0 = load_calibration_profile(tmp_path, "cam_test")
    assert p0["overall_status"] == "uncalibrated"

    # 1. Neutral card WB calibration succeeds on warm neutral card, rejects saturated colored object
    warm_card = Image.fromarray(np.full((240, 320, 3), [220, 198, 172], dtype=np.uint8), mode="RGB")
    p_wb = calibrate_white_balance_neutral_card(warm_card, tmp_path, camera_id="cam_test")
    assert p_wb["white_balance_color"]["calibrated"] is True
    assert p_wb["white_balance_color"]["validation"]["after_delta_ab"] < 2.0

    colored_obj = Image.fromarray(np.full((240, 320, 3), [230, 30, 120], dtype=np.uint8), mode="RGB")
    p_bad_wb = calibrate_white_balance_neutral_card(colored_obj, tmp_path, camera_id="cam_bad")
    assert p_bad_wb["white_balance_color"]["calibrated"] is False
    assert p_bad_wb["overall_status"] == "uncalibrated"

    # 2. 6-patch color reference chart reduces CIELAB error
    chart = np.zeros((200, 600, 3), dtype=np.float32)
    ref = np.array(
        [[0.92, 0.92, 0.92], [0.48, 0.48, 0.48], [0.75, 0.20, 0.22], [0.90, 0.78, 0.18], [0.24, 0.58, 0.28], [0.18, 0.34, 0.68]],
        dtype=np.float32,
    )
    for idx in range(6):
        chart[:, idx * 100 : (idx + 1) * 100, :] = np.clip(ref[idx] * np.array([0.92, 0.98, 1.08]), 0.0, 1.0)
    p_ch = calibrate_color_chart(Image.fromarray((chart * 255).astype(np.uint8), mode="RGB"), tmp_path, camera_id="cam_chart")
    assert p_ch["white_balance_color"]["calibrated"] is True
    assert p_ch["white_balance_color"]["validation"]["after_delta_ab"] < p_ch["white_balance_color"]["validation"]["before_delta_ab"]

    # 3. Illumination uniformity calibration improves gradient lighting
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    grad = 0.35 + 0.45 * (1.0 - xx / 320.0)
    grad_img = Image.fromarray(np.clip(np.stack([grad, grad, grad], axis=-1) * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    p_ill = calibrate_illumination_profile(grad_img, tmp_path, camera_id="cam_test")
    assert p_ill["illumination"]["calibrated"] is True
    assert p_ill["illumination"]["validation"]["after_uniformity"] > p_ill["illumination"]["validation"]["before_uniformity"]
    assert p_ill["overall_status"] == "calibrated"

    # 4. Checkerboard intrinsic calibration validates real checkerboard & rejects floral scene
    board = (((yy // 32) + (xx // 32)) % 2 == 0).astype(np.float32) * 230.0 + 15.0
    cb_img = Image.fromarray(np.stack([board, board, board], axis=-1).astype(np.uint8), mode="RGB")
    p_cb = calibrate_camera_intrinsics(cb_img, tmp_path, camera_id="cam_test")
    assert p_cb["camera_intrinsics"]["calibrated"] is True
    assert p_cb["camera_intrinsics"]["validation"]["corners_found"] >= 12

    floral = _make_floral_scene((220, 40, 40), size=(320, 240), seed=99)
    p_non_cb = calibrate_camera_intrinsics(floral, tmp_path, camera_id="cam_non_cb")
    assert p_non_cb["camera_intrinsics"]["calibrated"] is False

    # 5. History persisted & reset works cleanly
    hist = load_calibration_history(tmp_path)
    assert len(hist) >= 4
    p_rst = reset_calibration_profile(tmp_path, camera_id="cam_test")
    assert p_rst["overall_status"] == "uncalibrated"
