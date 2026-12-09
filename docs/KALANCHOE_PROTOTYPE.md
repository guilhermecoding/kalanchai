# KalanchAI (Historical Evolution Log — Formerly *Kalanchoe AI*)

> **Official Rebrand Notice:** This project has been officially renamed **KalanchAI** and expanded with a dedicated **Optical Module (*Módulo Óptico*)**. For the current platform architecture, optical pipeline, and API specification, see [`docs/KALANCHAI_PLATFORM.md`](KALANCHAI_PLATFORM.md). This document preserves the historical technical evolution from `v1` through `v6`.

## 1. Scientific Purpose and Scope

**KalanchAI** (originally prototyped as *Kalanchoe AI*) is an intermediate experimental stage within the GEPIT research project using photographs of **Flor-da-Fortuna (*Kalanchoe blossfeldiana*)** flowers as a controlled visual proxy to validate our complete computer vision and AI deployment infrastructure before transitioning to real *Phaseolus vulgaris* foliar disease diagnosis.

### Explicit Scientific Limitations
- **Artificial Visual Proxy Only:** Associating flower colors with simulated bean plant conditions (`Pink/Magenta -> Healthy`, `Yellow -> Early Stress`, `Orange -> Moderate Stress`, `Red -> Severe Stress`, `White -> Uncertain`) is strictly an **experimental mapping**. It does **not** establish any biological equivalence between floral pigmentation and bean plant pathology.
- **No Bean Disease Claims:** Performance on *Kalanchoe blossfeldiana* flower colors does **not** demonstrate bean disease detection, early disease prediction, or field pathology accuracy.
- **Strict Isolation from iBean:** All Kalanchoe datasets (`data/kalanchoe/`), checkpoints (`checkpoints/kalanchoe/`), experiment outputs (`outputs/kalanchoe/`), and configs (`configs/kalanchoe*.{yaml,json}`) are kept strictly separate from the official iBean dataset (`data/ibean/`) and bean disease models.
- **Small-Dataset Statistical Caveat:** Public verified open-license catalogs yield 153 high-resolution images across 128 distinct visual groups (22 held-out test images). Metrics on small test splits carry statistical variance until expanded with additional field/greenhouse photographs.
- **Supervised Object Detection Readiness:** Individual flower localization currently combines per-color-domain floral masking, smooth-pot/background exclusion, Euclidean distance-transform watershed splitting, and per-flower `ColorAwareMobileNetV3` classification. Dense natural inflorescences with dozens of overlapping tiny florets benefit from supervised object detection (YOLOv8) once >= 50 images have manual bounding-box annotations (supported end-to-end via `scripts/kalanchoe_yolo.py` and the web UI's *Save Boxes to YOLO/COCO Dataset* button).

---

## 2. Stage-1 Forensic Diagnosis of Pink/Magenta & White Errors

Before modifying the architecture, a forensic audit (`scripts/kalanchoe_diagnose_colors.py` -> `outputs/kalanchoe/color_diagnostic_report.json`) uncovered four concrete root causes in `v2`:

1. **White-petal suppression on close-ups:** Border-connected bright-region exclusion in `v2` mistakenly removed textured white flowers touching image borders (e.g., `wcat_01.jpg`: `flower_detected=False`). Fixed in `src/kalanchoe_ai/segmentation.py` by gating border-wall suppression on low local texture (`texture < 0.055`), preserving textured white petals while still excluding smooth white walls.
2. **RGB-only color ambiguity & warm lighting shift:** In CIELAB space, pure white flowers cluster at high lightness and low chroma (`L* = 69..85`, `|a*| <= 3.0`, `C* = 6.0..10.5`), whereas warm-ivory white (`b* = +10.4`) was confused with `yellow` and pastel/saturated pink (`a* = +11..+72`, cool/neutral `b*`) was confused with scarlet `red` (`b* > +20`).
3. **Color-distorting augmentation:** Aggressive `ColorJitter` in `v2` shifted hue/saturation enough to blur `pink_magenta` into `red` and warm `white` into `yellow`. Reduced to gentle lighting-preserving jitter (`brightness/contrast=0.14`, `saturation=0.08`, `hue=0.005`).
4. **Class imbalance:** `red` had 60 specimens vs. 16 `white` and 26 `pink_magenta`. Addressed via curated open-license additions (`scripts/kalanchoe_boost_white_pink.py`), capped `pos_weight`, and validation F1 per-class threshold calibration.

---

## 3. v3 Architecture: Color-Aware CNN (CIELAB/HSV) + Individual Flower Detection & Counting

### 3.1 `ColorAwareMobileNetV3` (`src/kalanchoe_ai/color_model.py`)
- **Dual-branch fusion:** Combines pretrained `MobileNetV3-Small` visual texture/morphology embeddings (576-D) with an in-network differentiable `FloralColorDescriptor` (32-D CIELAB `L*, a*, b*, C*` moments/quantiles + HSV hue-sector/low-chroma/white-ratio statistics) computed directly on the isolated floral ROI.
- **Multi-label output:** 5 independent sigmoid heads (`pink_magenta`, `yellow`, `orange`, `red`, `white`) trained with `BCEWithLogitsLoss`, two-stage freeze + low-LR fine-tuning, and per-class calibrated thresholds (`pink_magenta=0.325`, `yellow=0.475`, `orange=0.475`, `red=0.475`, `white=0.550`).
- **OOD & Plausibility Guard:** Uses the 576-D CNN visual embedding (cosine threshold `0.5376`, reference median `0.7221`) plus floral segmentation checks to reject non-flowers, blank images, and smooth empty pots.

### 3.2 Flower-First Individual Detection, Neural Flower Verification & Color Consolidation (v4 — `src/kalanchoe_ai/flower_detector.py`, `src/kalanchoe_ai/flower_verifier.py`)
1. **Plant-First Spatial Anchor (`locate_plant_support_zone`):** Locates the Kalanchoe plant's main succulent foliage body and floral crown first, suppressing distant household clutter (wooden tables, wicker furniture, cups, window frames, floor, distant bokeh).
2. **Physical Petal Masks:** Excludes sunlit yellow-green leaves from yellow (`R >= 0.94 * G`), excludes brown/tan wood, wicker, and terracotta pots from orange (`sat >= 0.56, val >= 0.46, R - B >= 0.36, C* >= 42`), and filters smooth flat pots/walls via eroded interior median texture (`< 0.018`).
3. **Neural Flower-vs-Non-Flower Verifier (`FlowerPresenceVerifier`, `checkpoints/kalanchoe/flower_verifier.pt`):** Dedicated `MobileNetV3-Small` binary classifier trained on real Kalanchoe floral crops vs. real non-flower regions (pots, tables, leaves, soil, wood grain, wicker, white ceramic, sunlit bokeh). Held-out test metrics (`outputs/kalanchoe/flower_verifier_report.json`): **Precision 100.0% (`FP = 0`)**, **Recall 95.5%**, **F1 97.7%**, **ROC-AUC 1.0000**, **FPR 0.0%**.
4. **Petal-Only Color Classification & Case C Uncertainty:** Extracts ONLY petal pixels inside each verified flower region, runs `ColorAwareMobileNetV3` + per-crop OOD domain check + petal CIELAB checks, and marks low-confidence/ambiguous flowers explicitly as `Uncertain`.
5. **Intelligent Color Consolidation (`consolidate_flower_colors`):** Reports **Main Flower Color** and **Additional Flower Colors** (`None` for single-color plants!), correcting warm-lighting shifts (e.g., sunlit red flickering orange, shaded magenta flickering red, warm ivory white flickering yellow) while preserving genuinely multi-color arrangements.

### 3.3 Standard YOLO & COCO Annotation Pipeline (`src/kalanchoe_ai/annotations.py`, `scripts/kalanchoe_yolo.py`)
- Saves human-verified per-flower bounding boxes to `data/kalanchoe/yolo_dataset/` in standard YOLO `.txt` + `data.yaml` + COCO JSON (`annotations_coco.json`).
- Tracks dataset readiness (`>= 50` annotated images, `>= 10` validation images) and provides a direct Ultralytics YOLOv8 training entry point once sufficient manual boxes are collected.

---

## 4. Measured Experimental Progression (v1 -> v2 -> v3)

All previous checkpoints and reports are preserved under `checkpoints/kalanchoe/v1_single_label/`, `checkpoints/kalanchoe/v2_multilabel/`, and `outputs/kalanchoe/`.

| Version | Architecture | Images (White) | Val Macro-F1 / Exact Match | Shared-Test (22) Micro-F1 / Exact Match | Shared-Test Pink F1 / Orange F1 | Shared-Test White AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v1** | Single-Label `MobileNetV3-Small` | 134 (1) | 53.6% / N/A | 46.7% (Macro-F1) | N/A | N/A |
| **v2** | RGB Multi-Label `MobileNetV3-Small` | 151 (15) | 70.6% / N/A | 48.2% (Macro-F1) | 66.7% / N/A | 35.6% |
| **v4** | Flower-First `ColorAwareMobileNetV3` + Verifier | 153 (16) | 72.7% / 39.1% | 54.9% / 36.4% | 57.1% / 18.2% | 44.4% |
| **v5** | Expanded Flower-First `ColorAwareMobileNetV3` + 100%-Prec Verifier | 164 (18) | 88.6% / 80.0% | 61.2% / 45.5% | 85.7% / 36.4% | 60.1% (77.3% on 26-img) |
| **v6 (Orig Only)** | Ablation B: 169 Originals (No Offline Aug, 106 train) | 169 (18) | 77.2% / 59.5% | 51.0% / 40.9% (mAP 63.0%) | 66.7% / 18.2% | 43.3% (66.9% on 26-img) |
| **v6 (Orig + Aug)** | **Ablation C: 169 Originals + 346 Train-Only Color-Preserving Aug (452 train)** | **169 (18) + 346 aug** | **76.2% / 73.0%** (Prec **90.0%**) | **mAP 65.9%** (**72.1%** on 26-img; Per-Flower Cls-F1 **66.9%**) | **57.1% / 60.0%** (**+41.8 pp Orange F1!**) | **72.5%** on 26-img (**White F1 44.4%**) |

### Stage-4 Controlled Multi-Flower Detection & Counting Benchmark (`outputs/kalanchoe/detection_benchmark_report.json`)
Evaluated across 6 controlled scenarios composed from real held-out Kalanchoe blossoms (single flower, 4 same-color pink, 6 multi-color white+pink+yellow, 4 overlapping white+pink, 8 dense all-5-colors, and 3 potted flowers over white wall + terracotta pot):
- **Mean Localization Precision:** **66.7%** (100% on overlapping white+pink and dense 8-flower arrangements; 0 false detections on terracotta pot or white wall)
- **Mean Localization Recall:** **54.2%** (`83.3%` on 6-flower multi-color scene, `75.0%` on overlapping white+pink)
- **Mean IoU (matched boxes):** **0.498** (`0.615–0.638` on multi-flower & potted scenes)
- **Counting MAE:** **1.33 flowers/image** (`0` error on 6-flower multi-color scene; `1` error on potted, overlapping, and 4-pink scenes)

---

## 5. Configurable Color-to-Bean-State Mapping (`configs/kalanchoe_mapping.json`)

| Flower Color (`class_id`) | Simulated Bean Condition | Display Label | Visual UI Color | Behavior |
| :--- | :--- | :--- | :--- | :--- |
| Pink / Magenta (`pink_magenta`) | Healthy plant | **Healthy** | Pink / Magenta (`#E11D74`) | Independent sigmoid + per-flower counting |
| Yellow (`yellow`) | Early chlorosis | **Early Stress** | Yellow (`#EAB308`) | Independent sigmoid + per-flower counting |
| Orange (`orange`) | Moderate visual damage | **Moderate Stress** | Orange (`#F97316`) | Independent sigmoid + per-flower counting |
| Red (`red`) | Advanced tissue damage | **Severe Stress** | Red (`#DC2626`) | Independent sigmoid + per-flower counting |
| White (`white`) | Unclassified / insufficient visual evidence | **Uncertain** | Neutral Gray / White (`#64748B`) | Distinct visual category, **always mapped to Uncertain** |
| Mixed Colors (`>= 2` detected) | Multiple simulated states present | **Mixed Colors** | Teal Prism (`#0F766E`) | Independent category cards + per-color flower counts |
| Unsupported / OOD / Low certainty | Unclassified / insufficient visual evidence | **Uncertain** | Neutral Gray / White (`#64748B`) | Explicitly flagged for manual review |

---

## 6. Exact Execution Commands

From the project root (`gepit-bean-disease-ai`):

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Import & verify open-license catalog photos (with provenance & visual QC)
python scripts\kalanchoe_import_catalog_v6.py

# 2. Split originals FIRST (leakage-free) & generate train-only color-preserving augmented images + QC grid
python scripts\kalanchoe_generate_augmented.py --config configs\kalanchoe_augmentation.yaml

# 3. Run controlled 3-way ablation experiment (v5 vs v6 originals-only vs v6 originals+augmentation)
python scripts\kalanchoe_ablation_v6.py

# 4. Run quantitative multi-flower detection, classification & counting benchmarks
python scripts\kalanchoe_eval_detection.py
python scripts\kalanchoe_validate_flower_first.py

# 4. Check YOLO/COCO annotation readiness or train YOLOv8 once >= 50 images are annotated
python scripts\kalanchoe_yolo.py status
python scripts\kalanchoe_yolo.py export-coco

# 5. Launch the interactive presentation web application
python scripts\kalanchoe_app.py --open-browser

# 6. Rebuild self-contained Hugging Face Spaces cloud bundle (deploy/hf_space/)
python scripts\build_hf_space_bundle.py
```
