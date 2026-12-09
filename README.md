# GEPIT Bean Disease AI (*Phaseolus vulgaris*)

Modular, reproducible Deep Learning and Computer Vision pipeline for classifying foliar diseases in common bean plants (*Phaseolus vulgaris*) using the **iBean** dataset (`AI-Lab-Makerere/ibean`).

---

## Scientific Scope & Methodological Clarity

To maintain scientific rigor in GEPIT research outputs, this system distinguishes clearly between three capabilities:

1. **RGB Image Classification (implemented):** Assigns one of three closed-set labels (`angular_leaf_spot`, `bean_rust`, `healthy`) and class probabilities to an entire RGB leaf photograph.
2. **Closed-Set Disease Identification (supported within iBean domain):** Distinguishes two specific fungal diseases — *Pseudocercospora griseola* (angular leaf spot) and *Uromyces appendiculatus* (bean rust) — from visually healthy leaves under field smartphone conditions. Other bean diseases and abiotic stresses are outside the closed label set.
3. **Pre-Symptomatic / Early Disease Detection (not yet demonstrated by iBean alone):** Standard iBean annotations do not contain severity scores (e.g., CIAT 1–9 scale) or days-post-inoculation (DPI) labels. While this pipeline preserves full leaf margins (`eval_resize_mode: "direct"`) to avoid cropping out peripheral lesions, validating true early-stage detection requires stage-labeled or longitudinal severity test subsets.

---

## Architecture Justification

The default model is **MobileNetV3-Small** (`IMAGENET1K_V1` pretrained weights, ~1.52M parameters after adapting `classifier[3]` to 3 classes):

- **Small-dataset generalization:** Official iBean has 1,034 training images (~345/class). Compact depthwise-separable architectures with Squeeze-and-Excitation (SE) blocks reduce overfitting risk compared to high-capacity networks.
- **Computational & field deployment efficiency:** Fast training on Google Colab T4 GPUs or CPU, and lightweight ONNX export (~6 MB FP32) suitable for laptops, mobile devices, or Raspberry Pi edge deployment without PyTorch.
- **Modularity for scientific benchmarking:** Additional baselines (`mobilenet_v3_large`, `efficientnet_b0`, `resnet18`, `convnext_tiny`) can be selected via `--arch` or `configs/default.yaml` without code changes.

---

## Project Structure

```text
gepit-bean-disease-ai/
├── README.md
├── pyproject.toml
├── requirements.txt                           # Full training/evaluation/ONNX export dependencies
├── requirements-edge.txt                      # Lightweight ONNX-only edge inference (no PyTorch)
├── configs/
│   └── default.yaml                           # Default reproducible experiment configuration
├── backups/
│   └── bean_mobilenetv3_small.original.ipynb  # Untouched backup of the original research notebook
├── notebooks/
│   └── bean_mobilenetv3_small_colab.ipynb     # Updated notebook for Google Colab (T4) or local Jupyter
├── scripts/
│   ├── inspect_dataset.py                     # Download, verify, deduplicate, and index dataset
│   ├── train.py                               # Train or resume a CNN model
│   ├── evaluate.py                            # Validation-first evaluation, metrics, confusion matrix, diagnostics
│   ├── predict.py                             # PyTorch inference on single images or folders
│   ├── export_onnx.py                         # Export ONNX + labels.json, parity check, CPU benchmark
│   └── infer_onnx.py                          # Standalone ONNX Runtime inference & benchmark (NO PyTorch)
├── src/bean_disease/
│   ├── config.py                              # ExperimentConfig dataclass & YAML/JSON serialization
│   ├── utils.py                               # Seeding, device detection, logging, native type helpers
│   ├── data/                                  # Official iBean downloader, integrity/MD5/dHash inspector, transforms, DataLoaders
│   ├── models/                                # Modular CNN factory, differential LR groups, PyTorch >=2.6 checkpoints
│   ├── training/                              # Resumable AMP trainer, warmup+cosine LR, early stopping, curves
│   ├── evaluation/                            # Metrics, confusion matrix, error analysis, diagnostic report
│   └── inference/                             # PyTorch predictor & ONNX exporter
├── tests/                                     # Automated pytest verification suite
├── data/                                      # Downloaded or local datasets
├── checkpoints/                               # Shared best checkpoints mirror
└── outputs/                                   # Run logs, metrics, plots, CSVs, ONNX artifacts
```

---

## Installation

### 1. Local Windows / Linux (Python >= 3.10)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

> For GPU acceleration on local Windows/Linux with NVIDIA GPUs, install the matching CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before `pip install -r requirements.txt`.

### 2. Google Colab (NVIDIA T4 GPU)

Open `notebooks/bean_mobilenetv3_small_colab.ipynb` in Google Colab, select **Runtime -> Change runtime type -> T4 GPU**, and run cells sequentially from top to bottom.

### 3. Lightweight Edge Inference (No PyTorch)

```bash
pip install -r requirements-edge.txt
```

---

## Dataset Configuration (iBean)

The pipeline supports four dataset acquisition modes via `dataset_source` in `configs/default.yaml` or CLI `--dataset-source`:

| Mode | Behavior |
| :--- | :--- |
| `ibean_official` *(default)* | Downloads the official Makerere AI Lab iBean splits (`1,034 train / 133 val / 128 test`, 500×500 RGB) from GCS ZIP archives, automatically falling back to Hugging Face `AI-Lab-Makerere/beans` if GCS returns HTTP 403. |
| `huggingface` | Downloads official iBean directly from Hugging Face `AI-Lab-Makerere/beans`. |
| `local` | Reads a local folder specified via `--data-root` (supports pre-split `train/val/test/<class>/` or flat `<class>/` layouts). |
| `kaggle` | Legacy fallback downloading `therealoise/bean-disease-dataset` via `kagglehub`. |

---

## Complete Execution Pipeline

### Step 1 — Download, Inspect, and Validate the Dataset

```powershell
python scripts/inspect_dataset.py --config configs/default.yaml
```

Using a local folder instead of downloading:

```powershell
python scripts/inspect_dataset.py --config configs/default.yaml --dataset-source local --data-root path/to/ibean
```

Outputs: `outputs/mobilenetv3_small/index.csv`, `dataset_report.json`, and `dataset_samples.png`.

### Step 2 — Train the Model (with Automatic Checkpointing & Resume)

```powershell
python scripts/train.py --config configs/default.yaml
```

Resume an interrupted run seamlessly from `last.pt`:

```powershell
python scripts/train.py --config configs/default.yaml --resume auto
```

Quick smoke test on a small subset (useful on CPU):

```powershell
python scripts/train.py --config configs/default.yaml --epochs 2 --batch-size 8 --max-train-samples 24 --max-val-samples 12 --max-test-samples 12 --out-dir outputs/smoke_test
```

Outputs: `best.pt`, `last.pt`, `history.csv`, `training_curves.png`, `train_summary.json`, `train.log`.

### Step 3 — Scientific Evaluation (Validation First, Test Once)

Evaluate on validation only (keeping test sealed during hyperparameter tuning):

```powershell
python scripts/evaluate.py --config configs/default.yaml --checkpoint outputs/mobilenetv3_small/best.pt --val-only
```

Final evaluation on both validation and test:

```powershell
python scripts/evaluate.py --config configs/default.yaml --checkpoint outputs/mobilenetv3_small/best.pt
```

Outputs in `outputs/mobilenetv3_small/evaluation/`:
- `evaluation_report.md` and `evaluation_report.json`
- `confusion_matrix_val.png` and `confusion_matrix_test.png`
- `predictions_val.csv` and `predictions_test.csv`
- `errors_test.jpg` (top-12 highest-confidence misclassifications)
- `training_curves.png`

### Step 4 — Predict New Bean Leaf Images (PyTorch)

```powershell
python scripts/predict.py --checkpoint outputs/mobilenetv3_small/best.pt --image path/to/leaf.jpg
```

### Step 5 — Export to ONNX and Run Standalone Edge Inference (No PyTorch)

Export and verify PyTorch vs. ONNX Runtime numerical parity (`max |delta logit| < 1e-3`):

```powershell
python scripts/export_onnx.py --checkpoint outputs/mobilenetv3_small/best.pt
```

Run standalone ONNX inference on an image (or folder) and CPU latency benchmark:

```powershell
python scripts/infer_onnx.py --model outputs/mobilenetv3_small/mobilenet_v3_small_beans.onnx --image path/to/leaf.jpg
python scripts/infer_onnx.py --model outputs/mobilenetv3_small/mobilenet_v3_small_beans.onnx --bench
```

---

## Automated Verification Suite

Run all unit and integration tests (data pipeline, transforms parity, model architectures, checkpoint save/resume, evaluation, PyTorch inference, ONNX export, standalone `infer_onnx.py`, and Kalanchoe AI prototype/UI):

```powershell
pytest
```

---

## Kalanchoe AI — Interactive Visual Proxy Prototype

The isolated **Flor-da-Fortuna (*Kalanchoe blossfeldiana*)** visual proxy prototype and presentation-ready web interface are documented in [docs/KALANCHOE_PROTOTYPE.md](docs/KALANCHOE_PROTOTYPE.md).

Quick start:

```powershell
python scripts/kalanchoe_build_dataset.py
python scripts/kalanchoe_train.py --config configs/kalanchoe.yaml
python scripts/kalanchoe_app.py --open-browser
```
