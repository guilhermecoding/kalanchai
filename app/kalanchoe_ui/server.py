"""FastAPI backend serving the KalanchAI Optical Inspection & Flower Analysis Platform."""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.annotations import save_yolo_annotation, summarize_yolo_annotations
from kalanchoe_ai.ingestion import (
    approve_staged_item,
    list_staged_items,
    reject_staged_item,
    stage_new_image,
)
from kalanchoe_ai.mapping import KalanchoeMapping
from kalanchoe_ai.optical import (
    DEFAULT_CAMERA_ID,
    BrowserCameraFrameSource,
    FileUploadAcquisitionSource,
    OpticalPreprocessConfig,
    assess_optical_quality,
    calibrate_camera_intrinsics,
    calibrate_color_chart,
    calibrate_illumination_profile,
    calibrate_white_balance_neutral_card,
    hardware_compatibility_info,
    list_calibration_profiles,
    list_traceable_analyses,
    load_calibration_history,
    load_calibration_profile,
    load_optical_session_record,
    preprocess_optical_image,
    reset_calibration_profile,
    sanitize_camera_id,
    save_optical_session_record,
    save_traceable_analysis_record,
)
from kalanchoe_ai.predictor import KalanchoePredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _pil_to_jpeg_data_url(img: Image.Image, max_side: int = 960, quality: int = 88) -> str:
    preview = img.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.convert("RGB").save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def create_app(
    checkpoint_path: str | Path | None = None,
    mapping_path: str | Path | None = None,
    data_root: str | Path | None = None,
    staging_dir: str | Path | None = None,
    metadata_csv: str | Path | None = None,
    eval_report_path: str | Path | None = None,
    yolo_root: str | Path | None = None,
    optical_sessions_dir: str | Path | None = None,
    calibration_dir: str | Path | None = None,
) -> FastAPI:
    """Create the KalanchAI FastAPI application (configurable for testing & production)."""
    ckpt = Path(checkpoint_path) if checkpoint_path else ROOT / "checkpoints" / "kalanchoe" / "best.pt"
    m_path = Path(mapping_path) if mapping_path else ROOT / "configs" / "kalanchoe_mapping.json"
    d_root = Path(data_root) if data_root else ROOT / "data" / "kalanchoe" / "dataset"
    s_dir = Path(staging_dir) if staging_dir else ROOT / "data" / "kalanchoe" / "staging"
    meta_csv = Path(metadata_csv) if metadata_csv else ROOT / "data" / "kalanchoe" / "metadata.csv"
    e_report = Path(eval_report_path) if eval_report_path else ROOT / "outputs" / "kalanchoe" / "evaluation_report.json"
    y_root = Path(yolo_root) if yolo_root else ROOT / "data" / "kalanchoe" / "yolo_dataset"
    opt_root = (
        Path(optical_sessions_dir)
        if optical_sessions_dir
        else ROOT / "data" / "kalanchoe" / "optical_sessions"
    )
    cal_root = (
        Path(calibration_dir)
        if calibration_dir
        else ROOT / "data" / "kalanchoe" / "optical_calibration"
    )

    upload_source = FileUploadAcquisitionSource()
    camera_source = BrowserCameraFrameSource()

    app = FastAPI(
        title="KalanchAI — Optical Inspection & Kalanchoe Flower Analysis Platform",
        version="2.0.0",
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    predictor = KalanchoePredictor(checkpoint_path=ckpt, mapping_path=m_path)
    app.state.predictor = predictor

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=(STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        predictor.reload_mapping()
        eval_summary: dict[str, Any] | None = None
        if e_report.exists():
            try:
                eval_summary = json.loads(e_report.read_text(encoding="utf-8"))
            except Exception:
                eval_summary = None

        sample_images: list[dict[str, str]] = []
        if d_root.exists():
            sample_dirs = list(predictor.mapping.supported_class_ids()) + ["mixed_colors"]
            for cid in sample_dirs:
                cls_dir = d_root / cid
                if cls_dir.is_dir():
                    files = sorted(
                        p for p in cls_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                    )
                    if files:
                        if cid == "mixed_colors":
                            info = predictor.mapping.mixed_colors_style
                        else:
                            info = predictor.mapping.get_class_info(cid)
                        sample_images.append(
                            {
                                "class_id": cid,
                                "filename": files[0].name,
                                "flower_color_label": info["flower_color_label"],
                                "display_label": info["display_label"],
                                "ui_color": info["ui_color"]["primary"],
                                "sample_url": f"/api/sample-image/{cid}/{files[0].name}",
                            }
                        )

        yolo_summary = summarize_yolo_annotations(y_root)
        aug_report_path = ROOT / "outputs" / "kalanchoe" / "dataset_inspection_report.json"
        aug_summary: dict[str, Any] | None = None
        if aug_report_path.exists():
            try:
                aug_summary = json.loads(aug_report_path.read_text(encoding="utf-8"))
            except Exception:
                aug_summary = None
        qc_grid_exists = (ROOT / "outputs" / "kalanchoe" / "augmentation_qc_grid.png").is_file()
        bench_path = ROOT / "outputs" / "kalanchoe" / "optical_benchmark_report.json"
        optical_benchmark: dict[str, Any] | None = None
        if bench_path.exists():
            try:
                optical_benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
            except Exception:
                optical_benchmark = None
        default_cal = load_calibration_profile(cal_root, DEFAULT_CAMERA_ID)
        return {
            "app_title": "KalanchAI",
            "subtitle": "Optical Inspection & Kalanchoe Flower Analysis Platform",
            "version": "2.1.0",
            "model_loaded": predictor.model_loaded,
            "arch": predictor.arch,
            "task_type": predictor.task_type,
            "checkpoint_epoch": predictor.checkpoint_epoch,
            "trained_classes": predictor.classes,
            "class_thresholds": predictor.class_thresholds,
            "device": str(predictor.device),
            "legend": predictor.mapping.legend_items(),
            "disclaimer": predictor.mapping.disclaimer,
            "thresholds": predictor.mapping.thresholds,
            "samples": sample_images,
            "evaluation_summary": eval_summary,
            "augmentation_summary": aug_summary,
            "has_augmentation_qc_grid": qc_grid_exists,
            "yolo_annotations": yolo_summary,
            "hardware_compatibility": hardware_compatibility_info(),
            "calibration_profile": default_cal,
            "optical_benchmark": optical_benchmark,
        }

    @app.get("/api/optical/hardware")
    async def get_optical_hardware() -> dict[str, Any]:
        return hardware_compatibility_info()

    @app.get("/api/optical/benchmark")
    async def get_optical_benchmark() -> dict[str, Any]:
        bench_path = ROOT / "outputs" / "kalanchoe" / "optical_benchmark_report.json"
        audit_path = ROOT / "outputs" / "kalanchoe" / "optical_audit_report.json"
        return {
            "benchmark": json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else None,
            "audit": json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None,
        }

    @app.get("/api/optical/analyses")
    async def get_optical_analyses(limit: int = 30) -> dict[str, Any]:
        return {"items": list_traceable_analyses(opt_root, limit=max(1, min(100, int(limit))))}

    @app.get("/api/optical/calibration")
    async def get_optical_calibration(camera_id: str = DEFAULT_CAMERA_ID) -> dict[str, Any]:
        cid = sanitize_camera_id(camera_id)
        return {
            "active_profile": load_calibration_profile(cal_root, cid),
            "profiles": list_calibration_profiles(cal_root),
            "history": load_calibration_history(cal_root, limit=30),
        }

    @app.post("/api/optical/calibration/white-balance")
    async def api_calibrate_white_balance(
        file: UploadFile = File(...),
        camera_id: str = Form(DEFAULT_CAMERA_ID),
        camera_label: str = Form("Default Optical Camera"),
        mode: str = Form("neutral_card"),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Calibration image is empty.")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Invalid calibration image: {err}") from err
        if mode.strip().lower() == "color_chart":
            prof = calibrate_color_chart(rgb, cal_root, camera_id=camera_id, camera_label=camera_label)
        else:
            prof = calibrate_white_balance_neutral_card(rgb, cal_root, camera_id=camera_id, camera_label=camera_label)
        return JSONResponse({"active_profile": prof, "history": load_calibration_history(cal_root, limit=30)})

    @app.post("/api/optical/calibration/illumination")
    async def api_calibrate_illumination(
        file: UploadFile = File(...),
        camera_id: str = Form(DEFAULT_CAMERA_ID),
        camera_label: str = Form("Default Optical Camera"),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Calibration image is empty.")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Invalid calibration image: {err}") from err
        prof = calibrate_illumination_profile(rgb, cal_root, camera_id=camera_id, camera_label=camera_label)
        return JSONResponse({"active_profile": prof, "history": load_calibration_history(cal_root, limit=30)})

    @app.post("/api/optical/calibration/camera")
    async def api_calibrate_camera(
        file: UploadFile = File(...),
        camera_id: str = Form(DEFAULT_CAMERA_ID),
        camera_label: str = Form("Default Optical Camera"),
        k1: float | None = Form(None),
        k2: float | None = Form(None),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Calibration image is empty.")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as err:
            raise HTTPException(status_code=400, detail=f"Invalid calibration image: {err}") from err
        prof = calibrate_camera_intrinsics(
            rgb, cal_root, camera_id=camera_id, camera_label=camera_label, k1_override=k1, k2_override=k2
        )
        return JSONResponse({"active_profile": prof, "history": load_calibration_history(cal_root, limit=30)})

    @app.post("/api/optical/calibration/reset")
    async def api_reset_calibration(
        camera_id: str = Form(DEFAULT_CAMERA_ID),
        camera_label: str = Form("Default Optical Camera"),
    ) -> JSONResponse:
        prof = reset_calibration_profile(cal_root, camera_id=camera_id, camera_label=camera_label)
        return JSONResponse({"active_profile": prof, "history": load_calibration_history(cal_root, limit=30)})

    @app.post("/api/optical/prepare")
    async def optical_prepare(
        file: UploadFile = File(...),
        source_type: str = Form("upload"),
        camera_id: str = Form(DEFAULT_CAMERA_ID),
        camera_label: str = Form("Default Optical Camera"),
        resize_max_side: int = Form(1024),
        lens_undistort: bool = Form(True),
        white_balance: bool = Form(True),
        illumination_norm: bool = Form(True),
        brightness_norm: bool = Form(True),
        contrast_enhance: bool = Form(True),
        denoise: bool = Form(True),
        sharpen_enhance: bool = Form(True),
    ) -> JSONResponse:
        """Acquire image (camera or device upload), preserve untouched original, apply calibrated optical preprocessing & quality checks."""
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded or captured image is empty.")
        if len(raw) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 20 MB maximum size.")

        src_key = source_type.strip().lower()
        source = camera_source if src_key == "camera" else upload_source
        cid = sanitize_camera_id(camera_id)
        try:
            orig_rgb, acq = source.acquire_bytes(
                raw_bytes=raw,
                filename=file.filename or ("camera_capture.jpg" if src_key == "camera" else "upload.jpg"),
                session_root=opt_root,
            )
            acq.camera_id = cid
            acq.camera_label = camera_label or cid
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

        cal_profile = load_calibration_profile(cal_root, cid, camera_label)
        cfg = OpticalPreprocessConfig(
            resize_max_side=max(256, min(2048, int(resize_max_side))),
            lens_undistort=bool(lens_undistort),
            white_balance=bool(white_balance),
            illumination_norm=bool(illumination_norm),
            brightness_norm=bool(brightness_norm),
            contrast_enhance=bool(contrast_enhance),
            denoise=bool(denoise),
            sharpen_enhance=bool(sharpen_enhance),
        )
        prep = preprocess_optical_image(orig_rgb, cfg, calibration_profile=cal_profile)
        quality_original = assess_optical_quality(orig_rgb)
        quality_processed = assess_optical_quality(prep.processed_image)

        proc_dir = opt_root / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        proc_path = proc_dir / f"{acq.session_id}_processed.jpg"
        prep.processed_image.save(proc_path, format="JPEG", quality=93)

        session_payload: dict[str, Any] = {
            "session_id": acq.session_id,
            "acquisition": acq.to_dict(),
            "processed_path": str(proc_path),
            "config": cfg.to_dict(),
            "calibration_profile_used": {
                "camera_id": cal_profile.get("camera_id"),
                "camera_label": cal_profile.get("camera_label"),
                "overall_status": cal_profile.get("overall_status"),
                "updated_at": cal_profile.get("updated_at"),
                "applied_summary": prep.calibration_applied,
            },
            "preprocessing": {
                "original_dimensions": list(prep.original_dimensions),
                "processed_dimensions": list(prep.processed_dimensions),
                "operations_log": prep.operations_log,
                "color_fidelity": prep.color_fidelity,
                "color_space_summary": prep.color_space_summary,
            },
            "quality_original": quality_original,
            "quality": quality_processed,
            "status": "prepared",
        }
        save_optical_session_record(opt_root, acq.session_id, session_payload)

        return JSONResponse(
            {
                **session_payload,
                "original_preview_data_url": _pil_to_jpeg_data_url(orig_rgb, max_side=960),
                "processed_preview_data_url": _pil_to_jpeg_data_url(prep.processed_image, max_side=960),
            }
        )

    @app.post("/api/optical/reprocess/{session_id}")
    async def optical_reprocess(
        session_id: str,
        resize_max_side: int = Form(1024),
        lens_undistort: bool = Form(True),
        white_balance: bool = Form(True),
        illumination_norm: bool = Form(True),
        brightness_norm: bool = Form(True),
        contrast_enhance: bool = Form(True),
        denoise: bool = Form(True),
        sharpen_enhance: bool = Form(True),
    ) -> JSONResponse:
        """Re-apply calibrated optical preprocessing to the preserved untouched original without re-uploading."""
        try:
            record = load_optical_session_record(opt_root, session_id)
        except (ValueError, FileNotFoundError) as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

        orig_path = Path(record["acquisition"]["original_path"])
        if not orig_path.is_file():
            raise HTTPException(status_code=404, detail="Preserved original image file is missing.")

        with Image.open(orig_path) as im:
            orig_rgb = ImageOps.exif_transpose(im).convert("RGB")

        cid = sanitize_camera_id(record["acquisition"].get("camera_id", DEFAULT_CAMERA_ID))
        cal_profile = load_calibration_profile(cal_root, cid, record["acquisition"].get("camera_label"))
        cfg = OpticalPreprocessConfig(
            resize_max_side=max(256, min(2048, int(resize_max_side))),
            lens_undistort=bool(lens_undistort),
            white_balance=bool(white_balance),
            illumination_norm=bool(illumination_norm),
            brightness_norm=bool(brightness_norm),
            contrast_enhance=bool(contrast_enhance),
            denoise=bool(denoise),
            sharpen_enhance=bool(sharpen_enhance),
        )
        prep = preprocess_optical_image(orig_rgb, cfg, calibration_profile=cal_profile)
        quality_processed = assess_optical_quality(prep.processed_image)

        proc_path = Path(record["processed_path"])
        proc_path.parent.mkdir(parents=True, exist_ok=True)
        prep.processed_image.save(proc_path, format="JPEG", quality=93)

        record["config"] = cfg.to_dict()
        record["calibration_profile_used"] = {
            "camera_id": cal_profile.get("camera_id"),
            "camera_label": cal_profile.get("camera_label"),
            "overall_status": cal_profile.get("overall_status"),
            "updated_at": cal_profile.get("updated_at"),
            "applied_summary": prep.calibration_applied,
        }
        record["preprocessing"] = {
            "original_dimensions": list(prep.original_dimensions),
            "processed_dimensions": list(prep.processed_dimensions),
            "operations_log": prep.operations_log,
            "color_fidelity": prep.color_fidelity,
            "color_space_summary": prep.color_space_summary,
        }
        record["quality"] = quality_processed
        record["status"] = "reprocessed"
        save_optical_session_record(opt_root, session_id, record)

        return JSONResponse(
            {
                **record,
                "original_preview_data_url": _pil_to_jpeg_data_url(orig_rgb, max_side=960),
                "processed_preview_data_url": _pil_to_jpeg_data_url(prep.processed_image, max_side=960),
            }
        )

    @app.post("/api/optical/analyze/{session_id}")
    async def optical_analyze(
        session_id: str,
        use_processed: bool = Form(True),
    ) -> JSONResponse:
        """Forward an approved Optical Module image directly into the KalanchAI Flower-First AI pipeline with full traceability."""
        predictor.reload_mapping()
        if not predictor.model_loaded:
            raise HTTPException(
                status_code=503,
                detail="Trained KalanchAI model checkpoint is not available yet. Run scripts/kalanchoe_train.py first.",
            )
        try:
            record = load_optical_session_record(opt_root, session_id)
        except (ValueError, FileNotFoundError) as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

        orig_path = Path(record["acquisition"]["original_path"])
        proc_path = Path(record["processed_path"])
        target_path = proc_path if (use_processed and proc_path.is_file()) else orig_path
        if not target_path.is_file():
            raise HTTPException(status_code=404, detail="Optical image file not found on disk.")

        with Image.open(orig_path) as o_im:
            orig_rgb = ImageOps.exif_transpose(o_im).convert("RGB")
        with Image.open(target_path) as t_im:
            target_rgb = ImageOps.exif_transpose(t_im).convert("RGB")

        try:
            result = predictor.predict_pil(
                target_rgb,
                filename=record["acquisition"].get("original_filename", f"{session_id}.jpg"),
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

        analyzed_at = time.strftime("%Y-%m-%d %H:%M:%S")
        result["optical_context"] = {
            "session_id": session_id,
            "source_type": record["acquisition"].get("source_type", "upload"),
            "camera_id": record["acquisition"].get("camera_id", DEFAULT_CAMERA_ID),
            "camera_label": record["acquisition"].get("camera_label", "Default Optical Camera"),
            "captured_at": record["acquisition"].get("captured_at"),
            "analyzed_at": analyzed_at,
            "original_filename": record["acquisition"].get("original_filename"),
            "used_processed_image": bool(use_processed),
            "calibration_profile_used": record.get("calibration_profile_used"),
            "quality": record.get("quality"),
            "preprocessing": record.get("preprocessing"),
            "original_preview_data_url": _pil_to_jpeg_data_url(orig_rgb, max_side=640),
            "processed_preview_data_url": _pil_to_jpeg_data_url(target_rgb, max_side=640),
        }

        # Persist complete traceable analysis record (Section 9)
        trace_record = {
            "session_id": session_id,
            "analyzed_at": analyzed_at,
            "original_image_path": str(orig_path),
            "original_md5": record["acquisition"].get("md5"),
            "processed_image_path": str(proc_path),
            "used_processed_image": bool(use_processed),
            "camera_id": record["acquisition"].get("camera_id", DEFAULT_CAMERA_ID),
            "camera_label": record["acquisition"].get("camera_label", "Default Optical Camera"),
            "source_type": record["acquisition"].get("source_type", "upload"),
            "calibration_profile_used": record.get("calibration_profile_used"),
            "preprocessing_operations": (record.get("preprocessing") or {}).get("operations_log", []),
            "color_fidelity": (record.get("preprocessing") or {}).get("color_fidelity"),
            "color_space_summary": (record.get("preprocessing") or {}).get("color_space_summary"),
            "optical_quality": record.get("quality"),
            "model_version": result.get("model_meta"),
            "predicted_class_id": result.get("predicted_class_id"),
            "predicted_flower_color": result.get("predicted_flower_color"),
            "confidence_pct": result.get("confidence_pct"),
            "color_summary": result.get("color_summary"),
            "flower_counting": {
                "total_flowers": (result.get("flower_counting") or {}).get("total_flowers", 0),
                "counts_by_category": (result.get("flower_counting") or {}).get("counts_by_category", {}),
                "detections": (result.get("flower_counting") or {}).get("detections", []),
            },
        }
        trace_path = save_traceable_analysis_record(opt_root, session_id, trace_record)
        result["optical_context"]["trace_record_path"] = str(trace_path)

        record["status"] = "analyzed"
        record["analyzed_at"] = analyzed_at
        save_optical_session_record(opt_root, session_id, record)
        return JSONResponse(result)

    @app.get("/api/augmentation-qc-grid")
    async def get_augmentation_qc_grid() -> FileResponse:
        qc_path = ROOT / "outputs" / "kalanchoe" / "augmentation_qc_grid.png"
        if not qc_path.is_file():
            raise HTTPException(status_code=404, detail="Augmentation QC grid not generated yet.")
        return FileResponse(qc_path)

    @app.post("/api/reload-model")
    async def reload_model() -> dict[str, Any]:
        predictor.reload_mapping()
        if predictor.checkpoint_path.exists():
            predictor._load_model()
        return {
            "reloaded": True,
            "model_loaded": predictor.model_loaded,
            "arch": predictor.arch,
            "task_type": predictor.task_type,
            "checkpoint_epoch": predictor.checkpoint_epoch,
            "trained_classes": predictor.classes,
        }

    @app.get("/api/sample-image/{class_id}/{filename}")
    async def get_sample_image(class_id: str, filename: str) -> FileResponse:
        # Strict path traversal protection
        if "/" in class_id or "\\" in class_id or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid sample path.")
        file_path = (d_root / class_id / filename).resolve()
        if not str(file_path).startswith(str(d_root.resolve())) or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Sample image not found.")
        return FileResponse(file_path)

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)) -> JSONResponse:
        predictor.reload_mapping()
        if not predictor.model_loaded:
            raise HTTPException(
                status_code=503,
                detail="Trained Kalanchoe model checkpoint is not available yet. Run scripts/kalanchoe_train.py first.",
            )
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 20 MB maximum size.")
        try:
            result = predictor.predict_bytes(raw, filename=file.filename or "upload.jpg")
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return JSONResponse(result)

    @app.get("/api/staging")
    async def get_staged() -> dict[str, Any]:
        return {"items": list_staged_items(s_dir)}

    @app.post("/api/staging/submit")
    async def submit_staged(
        file: UploadFile = File(...),
        proposed_label: str = Form(...),
        author: str = Form(""),
        source_note: str = Form(""),
        license_name: str = Form("User-contributed (GEPIT)"),
    ) -> JSONResponse:
        mapping = KalanchoeMapping.load(m_path)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            record = stage_new_image(
                image_bytes=raw,
                original_filename=file.filename or "submitted.jpg",
                proposed_label=proposed_label,
                mapping=mapping,
                staging_dir=s_dir,
                dataset_dir=d_root,
                author=author,
                source_note=source_note,
                license_name=license_name,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return JSONResponse(record)

    @app.post("/api/staging/{item_id}/approve")
    async def approve_staged(
        item_id: str,
        verified_label: str | None = Form(None),
        reviewer_note: str = Form(""),
    ) -> JSONResponse:
        mapping = KalanchoeMapping.load(m_path)
        try:
            record = approve_staged_item(
                item_id=item_id,
                verified_label=verified_label or None,
                reviewer_note=reviewer_note,
                staging_dir=s_dir,
                dataset_dir=d_root,
                metadata_csv=meta_csv,
                mapping=mapping,
            )
        except (FileNotFoundError, ValueError) as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return JSONResponse(record)

    @app.post("/api/staging/{item_id}/reject")
    async def reject_staged(item_id: str, reason: str = Form("")) -> JSONResponse:
        try:
            record = reject_staged_item(item_id=item_id, reason=reason, staging_dir=s_dir)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        return JSONResponse(record)

    @app.get("/api/yolo/status")
    async def get_yolo_status() -> dict[str, Any]:
        return summarize_yolo_annotations(y_root)

    @app.post("/api/yolo/annotate")
    async def save_yolo_boxes(
        file: UploadFile = File(...),
        boxes_json: str = Form(...),
        split: str = Form("train"),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        try:
            boxes = json.loads(boxes_json)
        except json.JSONDecodeError as err:
            raise HTTPException(status_code=400, detail=f"Invalid boxes_json: {err}") from err
        tmp_img = s_dir / f"_yolo_tmp_{file.filename or 'img.jpg'}"
        s_dir.mkdir(parents=True, exist_ok=True)
        tmp_img.write_bytes(raw)
        try:
            entry = save_yolo_annotation(
                image_path=tmp_img,
                boxes=boxes,
                split=split,
                yolo_root=y_root,
                provenance={"source": "ui_assisted_annotation", "original_filename": file.filename},
            )
        except Exception as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        finally:
            tmp_img.unlink(missing_ok=True)
        return JSONResponse(entry)

    return app


app = create_app()
