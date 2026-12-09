# KalanchAI — Optical Inspection & Kalanchoe Flower Analysis Platform (GEPIT)

> **Official Project Identity:** **KalanchAI** (formerly *Kalanchoe AI* in earlier prototypes).  
> **Scientific Disclaimer:** Flower color categories are experimental visual proxies for GEPIT computer vision and optical inspection validation (`Pink/Magenta → Healthy`, `Yellow → Early Stress`, `Orange → Moderate Stress`, `Red → Severe Stress`, `White → Uncertain`) and do **not** represent biological bean plant (*Phaseolus vulgaris*) pathology.

---

## 1. Platform Overview & Architecture

**KalanchAI** integrates a dedicated **Optical Module (*Módulo Óptico*)** directly with our **Flower-First Computer Vision AI Engine** inside one unified scientific web platform:

```
┌────────────────────────────────────────────────────────────────────────────┐
│                     KalanchAI Modular Vision Pipeline                      │
├──────────────────────┬───────────────────────┬─────────────────────────────┤
│ 1. Acquisition Layer │ 2. Optical Processing │ 3. Quality Assessment (QC)  │
│  • Browser Camera    │  • Aspect-Preserving  │  • Laplacian Variance Blur  │
│    (WebRTC API)      │    Resize (≤1024px)   │  • Exposure / Luminance     │
│  • Device Upload     │  • Conservative White │  • Immerkaer Noise Sigma    │
│    (JPG/PNG/WEBP)    │    Balance (±6% max)  │  • Resolution & Color Cast  │
│  • Preserved Untouched│ • Bounded Gamma      │  • Flower Visibility (ROI)  │
│    Originals         │  • Noise-Gated Denoise│  • 3-Tier Actionable Status  │
│  • HardwareCamera    │  • CIELAB Δab Guard   │    (User Override Allowed)  │
│    Adapter (Future)  │  • Full Audit Log     │                             │
└──────────┬───────────┴───────────┬───────────┴──────────────┬──────────────┘
           └───────────────────────┴──────────────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     4. KalanchAI Flower-First AI Engine                    │
│  • Plant-Anchored Floral Segmentation (removes pots, tables, backgrounds)  │
│  • Neural FlowerPresenceVerifier (v4: 100.0% precision, 0.0% FPR on test)  │
│  • ColorAwareMobileNetV3 (CNN 576-D + CIELAB/HSV 32-D Multi-Label, v6)     │
│  • Individual Flower Counting + Main vs. Additional Color Consolidation    │
└────────────────────────────────────────────────────────────────────────────┘
```

### Strict Project Isolation
- **KalanchAI** (`src/kalanchoe_ai/`, `app/kalanchoe_ui/`, `data/kalanchoe/`, `checkpoints/kalanchoe/`, `outputs/kalanchoe/`) remains strictly isolated from the official **iBean (*Phaseolus vulgaris*)** disease classification pipeline (`src/bean_disease/`, `data/ibean/`).
- Internal Python package names (`src/kalanchoe_ai/`) and checkpoint paths (`checkpoints/kalanchoe/`) were intentionally preserved for stability and full backward compatibility across tests and datasets.

---

## 2. Dedicated Optical Module (`src/kalanchoe_ai/optical/`)

### 2.1 Acquisition (`acquisition.py`)
- **`FileUploadAcquisitionSource` (Operational):** Validates JPG, JPEG, PNG, and WEBP uploads (max 20 MB, min `64×64px`), applies EXIF orientation correction, computes MD5 hash, and saves the **untouched original** under `data/kalanchoe/optical_sessions/originals/`.
- **`BrowserCameraFrameSource` (Operational):** Receives frames captured via the browser's standard WebRTC `navigator.mediaDevices.getUserMedia` API with explicit user permission handling, clear error messages when permission is denied or no camera is present, multi-capture session gallery, and seamless fallback to Device Upload. Both camera captures and device uploads flow through the **exact same** preprocessing, quality, and AI pipeline.
- **`HardwareCameraAdapter` (Future Hardware Extension — Not Connected / Not Tested):** Abstract extension stub prepared for future integration with external USB/UVC webcams, embedded camera modules (e.g., Raspberry Pi / Jetson), or controlled macro stands. **KalanchAI does not currently integrate or claim tested support for microscopes, spectrometers, or specialized multispectral optical sensors.**

### 2.2 Color-Preserving Optical Preprocessing (`preprocessing.py`)
Designed to stabilize lighting and framing **without distorting biological flower colors**:
1. **Aspect-ratio-preserving resize** (default max side `1024px`, Lanczos resampling).
2. **Conservative neutral-pixel white balance:** Estimates mild color cast strictly from low-saturation neutral surfaces (`sat ≤ 0.14`, ≥ 4% area), blends at 22% strength, and hard-clamps RGB channel gains to `[0.94, 1.06]`. Skipped automatically if no neutral reference exists.
3. **Controlled brightness / gamma stabilization:** Only nudges clear underexposure (`mean_lum < 0.34`, `gamma ≥ 0.86`) or overexposure (`mean_lum > 0.78`, `gamma ≤ 1.12`).
4. **Noise-gated edge-preserving mild denoising:** Activates only when measured Immerkaer Laplacian noise `σ ≥ 7.5`.
5. **Gentle contrast lift:** Activates only on flat low-contrast captures (`lum_std < 0.16`, factor `1.08×`).
6. **Automatic CIELAB Petal Color-Fidelity Guard:** Measures median CIELAB `(L*, a*, b*, C*)` strictly inside the segmented floral ROI before and after preprocessing. If chromatic drift exceeds `Δab > 5.5` (for low-chroma white flowers) or `Δab > 9.0` (for chromatic flowers), lighting/color edits are automatically reverted and logged.
7. **Complete auditability:** Every step is recorded in `operations_log`, while the untouched original remains stored separately for side-by-side comparison and reprocessing.

### 2.3 Objective Optical Quality Assessment (`quality.py`)
Computes transparent, strictly real image-processing indicators (zero fabricated physical or spectrometric readings):
- **Sharpness / Blur:** 2D Laplacian variance + Sobel edge energy.
- **Illumination / Exposure:** Mean luminance, contrast standard deviation, underexposed % (`< 6%`), overexposed % (`> 96%`).
- **Sensor Noise:** Immerkaer 2D Laplacian `σ`.
- **Resolution & Aspect:** Width, height, megapixels.
- **Neutral Color Cast Index:** RGB channel spread on neutral surfaces.
- **Flower Visibility:** Reuses KalanchAI's Flower-First segmentation (`segment_flower_roi`) to verify floral coverage.

Maps into three clear statuses (while always allowing explicit user override):
- **`Suitable for analysis`** (`score ≥ 75`, no high-severity issues)
- **`Suitable with limitations`** (`score ≥ 45`, at most one high-severity issue)
- **`Image quality insufficient`** (severe blur, darkness, overexposure, low resolution, or missing flower region)

---

## 3. REST API Endpoints (`app/kalanchoe_ui/server.py`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serves the KalanchAI web platform (Dashboard, Optical Module, Flower Analysis, Dataset, Model Performance, Analysis History, Settings) |
| `/api/status` | `GET` | Returns KalanchAI platform metadata, model checkpoint info, dataset & augmentation counts, YOLO readiness, and hardware compatibility |
| `/api/optical/hardware` | `GET` | Returns operational acquisition sources vs. documented future `HardwareCameraAdapter` status |
| `/api/optical/prepare` | `POST` | Acquires camera frame or uploaded file, preserves untouched original, runs optical preprocessing + quality assessment, and returns preview data URLs + telemetry |
| `/api/optical/reprocess/{session_id}` | `POST` | Re-applies updated preprocessing toggles directly to the preserved untouched original without re-uploading |
| `/api/optical/analyze/{session_id}` | `POST` | Forwards approved optical image (preprocessed or untouched original) into the KalanchAI Flower-First AI engine and returns complete AI diagnostics + `optical_context` |
| `/api/predict` | `POST` | Direct Flower-First AI analysis endpoint (backward compatible) |
| `/api/staging/*` & `/api/yolo/*` | `GET/POST` | Safe isolated dataset staging queue and YOLO/COCO bounding-box export |

---

## 4. Optical Color-Preservation Validation Results

Validated via `scripts/kalanchai_validate_optical.py` on **18 real curated *Kalanchoe blossfeldiana* photographs** spanning all 5 color classes (`white`, `pink_magenta`, `yellow`, `orange`, `red`) plus `mixed_colors` (report saved to `outputs/kalanchoe/optical_validation_report.json`):
- **CIELAB Color Fidelity Pass Rate:** `18 / 18` (**100.0%**, measured `Δab` range `0.00 – 3.36`)
- **Before vs. After AI Main-Color Consistency:** `18 / 18` (**100.0%**, zero artificial color flips introduced by optical preprocessing)

---

## 5. Known Limitations & Future Roadmap

1. **No physical optical hardware drivers tested yet:** Browser WebRTC cameras and device uploads are operational; USB/UVC, embedded camera boards, and controlled macro rigs require implementing a concrete subclass of `HardwareCameraAdapter` once physical hardware is available.
2. **Browser camera security requirement:** WebRTC `getUserMedia` requires a secure context (`https://` or `http://localhost` / `http://127.0.0.1`).
3. **White class sample count (`18` verified original images):** Expanding curated original White photographs and collecting ≥ 50 verified multi-flower YOLO/COCO bounding-box annotations remains the highest-leverage next step for accuracy.


---

## 6. Optical Calibration System, Traceability & Quantitative Benchmark (v2.1)

### 6.1 Reproducible Optical Calibration (`src/kalanchoe_ai/optical/calibration.py`)
Per-camera calibration profiles (`data/kalanchoe/optical_calibration/profiles/<camera_id>.json`) and append-only calibration history (`calibration_history.json`) implement four auditable subsystems in pure NumPy/SciPy (zero heavy binary dependencies):
1. **Camera Intrinsics & Lens Distortion (`POST /api/optical/calibration/camera`):** Validates resolution/aspect ratio, detects checkerboard X-junction saddle corners via Hessian determinant (`-det(H)`) + orthogonal 2D lattice verification + achromatic check (rejecting non-checkerboard scenes), estimates radial distortion (`k1`, `k2`), and applies Brown-Conrady radial undistortion (`scipy.ndimage.map_coordinates`).
2. **White Balance & Color Chart (`POST /api/optical/calibration/white-balance`):**
   - *Neutral White/Gray Card:* Rejects chromatic (`median_sat > 0.28`) or clipped targets, computes bounded RGB gains `[0.82, 1.18]`, and validates CIELAB `Δab` reduction toward neutral (`a*=0, b*=0`).
   - *6-Patch Color Reference Strip:* Fits a ridge-regularized 3×3 linear RGB correction matrix around Identity (bounded `±0.18` off-identity) and validates mean CIELAB `Δab` reduction.
3. **Illumination Uniformity & Flat-Field (`POST /api/optical/calibration/illumination`):** Profiles 3×3 spatial luminance uniformity, clipping, and specular glare hotspots, generating a smooth, bounded `[0.88, 1.14]` 3×3 flat-field gain map.
4. **Strict Status Honesty:** Every camera profile starts strictly as `"uncalibrated"`, transitions to `"partially_calibrated"` when a subset is validated, and only reaches `"calibrated"` once both White Balance/Color AND Illumination calibration pass validation.

### 6.2 Full Analysis Traceability (`GET /api/optical/analyses`)
Every specimen analyzed through `POST /api/optical/analyze/{session_id}` persists an immutable JSON trace under `data/kalanchoe/optical_sessions/analyses/<session_id>_analysis.json` recording original image path & MD5, processed image path, camera ID/label, calibration profile snapshot, preprocessing operations log, RGB/HSV/CIELAB petal telemetry, optical quality assessment, model version, detected flowers, color classifications, confidence scores, counting results, and timestamp.

### 6.3 Controlled Benchmark & Dataset Quality Audit (`outputs/kalanchoe/optical_benchmark_report.json`)
- **Dataset Quality Audit (`169` original verified images):** `0` exact duplicates, `2` perceptual near-duplicates (`hamming = 3`, both within `yellow`), optical quality tiers: `159` approved (`94.1%`), `8` accepted with warnings (`4.7%`), `2` flagged low quality (`1.2%`); class imbalance ratio `4.07:1` (`57` red vs. `14` white).
- **Controlled Calibration Validation:**
  - Neutral white card (warm tungsten cast): neutral `Δab 16.27 → 0.01` (`validated = True`)
  - 6-patch color chart (cool shift): mean `Δab 8.54 → 1.26` (`validated = True`)
  - Illumination flat-field (side lighting gradient): uniformity `0.701 → 0.793` (`validated = True`)
  - Checkerboard intrinsic target: `63` corners, `0.0 px` regularity error (`validated = True`; flower photo correctly rejected `0` corners)
  - Inter-capture color consistency under warm cast: `13.35 Δab (inconsistent) → 4.69 Δab (consistent)` after neutral WB calibration
- **Independent Held-Out Test Split (`26` images, `outputs/kalanchoe/index.csv`):**
  - Overall Main-Color Accuracy: `17/26` (**65.4%**), Macro-F1 **67.7%** (`Pink/Magenta` Recall `100%` / F1 `80.0%`, `Yellow` Precision `100%` / F1 `88.9%`, `0` Yellow↔Orange confusions), identical before vs. after optical preprocessing (`mean Δab = 1.2`).
  - Documented bottleneck: 2 macro white test photos (`inat_339617473_0.jpg`, `inat_boost_361109424.jpg`) received `vprob = 0.000–0.008` from the `v4` `FlowerPresenceVerifier` (which maintains `0.0%` false positives on white pots/walls) due to white-class scarcity (`14` original plants), and `4` deep red-orange coral boundary specimens showed `Red↔Orange` confusion.
