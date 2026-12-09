"""Modular Optical Acquisition Layer for KalanchAI.

Separates image acquisition from preprocessing, quality assessment, and AI inference so that
browser camera streams, device uploads, and future external camera adapters share one clean contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any
import uuid

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class AcquiredOpticalImage:
    """Immutable metadata record for an acquired original photograph."""

    session_id: str
    source_type: str  # "camera" | "upload" | "hardware_camera"
    original_filename: str
    captured_at: str
    original_path: Path
    width: int
    height: int
    image_format: str
    file_size_bytes: int
    md5: str
    camera_id: str = "default_optical_camera"
    camera_label: str = "Default Optical Camera"

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "source_type": self.source_type,
            "original_filename": self.original_filename,
            "captured_at": self.captured_at,
            "original_path": str(self.original_path),
            "width": self.width,
            "height": self.height,
            "image_format": self.image_format,
            "file_size_bytes": self.file_size_bytes,
            "md5": self.md5,
            "camera_id": self.camera_id,
            "camera_label": self.camera_label,
        }


class OpticalAcquisitionSource(ABC):
    """Abstract base interface for KalanchAI image acquisition sources."""

    source_name: str = "abstract"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this acquisition source is currently operational."""

    @abstractmethod
    def acquire_bytes(self, raw_bytes: bytes, filename: str, session_root: Path) -> tuple[Image.Image, AcquiredOpticalImage]:
        """Validate, preserve the untouched original, and return (PIL Image, AcquiredOpticalImage)."""


def _validate_and_store_original(
    raw_bytes: bytes,
    filename: str,
    source_type: str,
    session_root: Path,
) -> tuple[Image.Image, AcquiredOpticalImage]:
    if not raw_bytes:
        raise ValueError("Uploaded or captured image payload is empty.")

    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{ext}'. Supported formats: JPG, JPEG, PNG, WEBP.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as raw_im:
            fmt = str(raw_im.format or ext.lstrip(".").upper() or "JPEG").upper()
            rgb = ImageOps.exif_transpose(raw_im).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    w, h = rgb.size
    if w < 64 or h < 64:
        raise ValueError(f"Image resolution ({w}x{h}px) is below minimum 64x64px.")

    session_id = f"opt_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
    orig_dir = session_root / "originals"
    orig_dir.mkdir(parents=True, exist_ok=True)
    save_ext = ext if ext in ALLOWED_EXTENSIONS else ".jpg"
    orig_path = orig_dir / f"{session_id}{save_ext}"
    orig_path.write_bytes(raw_bytes)

    record = AcquiredOpticalImage(
        session_id=session_id,
        source_type=source_type,
        original_filename=filename or f"{session_id}{save_ext}",
        captured_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        original_path=orig_path,
        width=int(w),
        height=int(h),
        image_format=fmt,
        file_size_bytes=len(raw_bytes),
        md5=hashlib.md5(raw_bytes).hexdigest(),
    )
    return rgb, record


class FileUploadAcquisitionSource(OpticalAcquisitionSource):
    """Handles validated JPG/JPEG/PNG/WEBP image uploads from user devices."""

    source_name = "upload"

    def is_available(self) -> bool:
        return True

    def acquire_bytes(self, raw_bytes: bytes, filename: str, session_root: Path) -> tuple[Image.Image, AcquiredOpticalImage]:
        return _validate_and_store_original(raw_bytes, filename, source_type="upload", session_root=session_root)


class BrowserCameraFrameSource(OpticalAcquisitionSource):
    """Handles frames captured from the user's browser camera (WebRTC / MediaDevices API)."""

    source_name = "camera"

    def is_available(self) -> bool:
        return True

    def acquire_bytes(self, raw_bytes: bytes, filename: str, session_root: Path) -> tuple[Image.Image, AcquiredOpticalImage]:
        safe_name = filename or f"camera_capture_{int(time.time())}.jpg"
        return _validate_and_store_original(raw_bytes, safe_name, source_type="camera", session_root=session_root)


class HardwareCameraAdapter(OpticalAcquisitionSource):
    """Extension stub for future direct USB/UVC/embedded camera integration.

    NOTE: No dedicated physical optical microscope, spectrometer, or industrial camera
    is integrated or tested in this software release. Implement a concrete subclass using
    OpenCV VideoCapture or a vendor SDK when physical hardware is connected.
    """

    source_name = "hardware_camera"

    def is_available(self) -> bool:
        return False

    def acquire_bytes(self, raw_bytes: bytes, filename: str, session_root: Path) -> tuple[Image.Image, AcquiredOpticalImage]:
        raise NotImplementedError(
            "No dedicated physical camera hardware driver is connected. "
            "Use browser camera acquisition or device image upload."
        )


def hardware_compatibility_info() -> dict[str, Any]:
    """Honest report of supported vs. future optical acquisition capabilities."""
    return {
        "operational_sources": [
            {
                "id": "browser_camera",
                "name": "Browser Camera (WebRTC MediaDevices API)",
                "status": "operational",
                "requirements": "HTTPS or localhost context, compatible webcam or mobile camera, and explicit user permission.",
            },
            {
                "id": "device_upload",
                "name": "Device File Import",
                "status": "operational",
                "requirements": "JPG, JPEG, PNG, or WEBP photographs (minimum 64x64px; recommended >= 480px).",
            },
        ],
        "future_hardware_extension": {
            "adapter_class": "kalanchoe_ai.optical.acquisition.HardwareCameraAdapter",
            "status": "not_connected_or_tested",
            "planned_targets": ["USB/UVC webcams", "Embedded camera modules (e.g., Raspberry Pi / Jetson)", "Controlled macro stands"],
            "disclaimer": (
                "KalanchAI does NOT currently integrate or claim tested support for microscopes, "
                "spectrometers, or specialized multispectral optical sensors."
            ),
        },
    }


def save_optical_session_record(session_root: Path, session_id: str, payload: dict[str, Any]) -> Path:
    meta_dir = session_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out = meta_dir / f"{session_id}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_optical_session_record(session_root: Path, session_id: str) -> dict[str, Any]:
    if "/" in session_id or "\\" in session_id or ".." in session_id:
        raise ValueError("Invalid optical session identifier.")
    path = session_root / "metadata" / f"{session_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Optical session not found: {session_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_traceable_analysis_record(session_root: Path, session_id: str, trace_payload: dict[str, Any]) -> Path:
    """Store a complete, auditable analysis trace linking original, processed, calibration, quality, and AI outputs."""
    analyses_dir = session_root / "analyses"
    analyses_dir.mkdir(parents=True, exist_ok=True)
    out = analyses_dir / f"{session_id}_analysis.json"
    out.write_text(json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def list_traceable_analyses(session_root: Path, limit: int = 30) -> list[dict[str, Any]]:
    """Return recent traceable optical-to-AI analysis records (newest first)."""
    analyses_dir = session_root / "analyses"
    if not analyses_dir.is_dir():
        return []
    files = sorted(analyses_dir.glob("*_analysis.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    records: list[dict[str, Any]] = []
    for p in files[:limit]:
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return records
