"""Build a lightweight, self-contained Hugging Face Spaces (Docker) bundle for KalanchAI.

Creates `deploy/hf_space/` (~10 MB) ready to upload directly to a free Hugging Face Space
(CPU Basic: 2 vCPU, 16 GB RAM, $0/month, permanent HTTPS URL 24/7).
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "hf_space"

HF_SPACE_README = """---
title: KalanchAI
emoji: 🔬
colorFrom: pink
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# KalanchAI — Optical Inspection & Kalanchoe Flower Analysis Platform (GEPIT)

Interactive computer vision and optical inspection platform developed under the **GEPIT** research project
using *Kalanchoe blossfeldiana* flowers as visual proxies to validate our Optical Module and Deep Learning
pipeline before real *Phaseolus vulgaris* foliar disease classification.

> **Scientific Disclaimer:** Flower color categories are artificial experimental proxies
> (`Pink/Magenta -> Healthy`, `Yellow -> Early Stress`, `Orange -> Moderate Stress`,
> `Red -> Severe Stress`, `White -> Uncertain`) and do **not** represent biological bean
> plant pathology.
"""

DOCKERFILE = """FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    PYTHONPATH=/app/src:/app \\
    PORT=7860

WORKDIR /app

# Install CPU-only PyTorch first (compact image size) and app dependencies
COPY requirements-space.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \\
        torch torchvision && \\
    pip install --no-cache-dir -r requirements-space.txt

COPY app ./app
COPY src ./src
COPY configs ./configs
COPY checkpoints ./checkpoints
COPY outputs ./outputs
COPY data ./data

RUN mkdir -p data/kalanchoe/staging data/kalanchoe/optical_sessions

EXPOSE 7860
CMD ["uvicorn", "app.kalanchoe_ui.server:app", "--host", "0.0.0.0", "--port", "7860"]
"""

REQUIREMENTS_SPACE = """numpy>=1.24.0
scipy>=1.10.0
pandas>=2.0.0
Pillow>=10.0.0
PyYAML>=6.0
scikit-learn>=1.3.0
tqdm>=4.65.0
matplotlib>=3.7.0
fastapi>=0.110.0
uvicorn>=0.28.0
python-multipart>=0.0.9
"""


def build_bundle() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "README.md").write_text(HF_SPACE_README, encoding="utf-8")
    (OUT / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (OUT / "requirements-space.txt").write_text(REQUIREMENTS_SPACE, encoding="utf-8")

    # Copy FastAPI app and static frontend
    shutil.copytree(
        ROOT / "app",
        OUT / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # Copy required Python source packages
    shutil.copytree(
        ROOT / "src",
        OUT / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # Copy Kalanchoe configs only (strictly isolated from iBean)
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    for name in ("kalanchoe_mapping.json", "kalanchoe.yaml"):
        src_cfg = ROOT / "configs" / name
        if src_cfg.exists():
            shutil.copy2(src_cfg, OUT / "configs" / name)

    # Copy trained Kalanchoe checkpoints (ColorAwareMobileNetV3 + Neural FlowerPresenceVerifier)
    ckpt_src = ROOT / "checkpoints" / "kalanchoe" / "best.pt"
    if not ckpt_src.exists():
        raise FileNotFoundError(f"Trained Kalanchoe checkpoint not found: {ckpt_src}")
    ckpt_dst = OUT / "checkpoints" / "kalanchoe"
    ckpt_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_src, ckpt_dst / "best.pt")
    verifier_src = ROOT / "checkpoints" / "kalanchoe" / "flower_verifier.pt"
    if verifier_src.exists():
        shutil.copy2(verifier_src, ckpt_dst / "flower_verifier.pt")

    # Copy evaluation summary JSON, augmentation inspection report, and QC visual grid for Scientific Scope tab
    eval_dst = OUT / "outputs" / "kalanchoe"
    eval_dst.mkdir(parents=True, exist_ok=True)
    for out_name in (
        "evaluation_report.json",
        "dataset_inspection_report.json",
        "augmentation_qc_grid.png",
        "optical_benchmark_report.json",
        "optical_audit_report.json",
    ):
        src_file = ROOT / "outputs" / "kalanchoe" / out_name
        if src_file.exists():
            shutil.copy2(src_file, eval_dst / out_name)

    # Copy 1 verified sample image per class so Quick Demo buttons work in the cloud Space
    dataset_src = ROOT / "data" / "kalanchoe" / "dataset"
    if dataset_src.exists():
        for cls_dir in sorted(p for p in dataset_src.iterdir() if p.is_dir()):
            imgs = sorted(
                f for f in cls_dir.iterdir()
                if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            if imgs:
                dst_cls = OUT / "data" / "kalanchoe" / "dataset" / cls_dir.name
                dst_cls.mkdir(parents=True, exist_ok=True)
                shutil.copy2(imgs[0], dst_cls / imgs[0].name)

    (OUT / "data" / "kalanchoe" / "staging").mkdir(parents=True, exist_ok=True)
    (OUT / "data" / "kalanchoe" / "optical_sessions").mkdir(parents=True, exist_ok=True)
    (OUT / "data" / "kalanchoe" / "optical_calibration").mkdir(parents=True, exist_ok=True)

    total_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"Built Hugging Face Spaces bundle at: {OUT}")
    print(f"Total bundle size: {total_bytes / 1e6:.2f} MB")
    return OUT


if __name__ == "__main__":
    build_bundle()
