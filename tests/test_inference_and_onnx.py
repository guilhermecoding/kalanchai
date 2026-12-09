"""End-to-end tests for evaluation, PyTorch prediction, ONNX export, and standalone infer_onnx.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_dataset_index
from bean_disease.evaluation import evaluate_checkpoint
from bean_disease.inference import BeanDiseasePredictor, export_checkpoint_to_onnx
from bean_disease.training import train_model
from bean_disease.utils import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _build_mock_dataset(root: Path) -> Path:
    classes = ["angular_leaf_spot", "bean_rust", "healthy"]
    seed = 500
    for split, n_per_class in (("train", 4), ("val", 2), ("test", 2)):
        for c_idx, cls_name in enumerate(classes):
            for i in range(n_per_class):
                seed += 1
                rng = np.random.default_rng(seed)
                arr = rng.integers(30, 210, size=(96, 96, 3), dtype=np.uint8)
                arr[:, :, c_idx] = np.clip(arr[:, :, c_idx].astype(np.int32) + 35, 0, 255).astype(np.uint8)
                out_file = root / split / cls_name / f"leaf_{i}.png"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr, mode="RGB").save(out_file)
    return root


def test_full_evaluation_inference_and_onnx_pipeline(tmp_path: Path) -> None:
    seed_everything(42)
    data_root = _build_mock_dataset(tmp_path / "data")
    out_dir = tmp_path / "run"

    cfg = ExperimentConfig(
        dataset_source="local",
        data_root=str(data_root),
        out_dir=str(out_dir),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        arch="mobilenet_v3_small",
        pretrained=False,
        img_size=96,
        batch_size=4,
        epochs=2,
        warmup_epochs=1,
        use_amp=False,
        num_workers=0,
    )
    df, classes, _ = build_dataset_index(data_root, cfg, out_dir=out_dir)
    train_summary = train_model(df=df, classes=classes, cfg=cfg, device=torch.device("cpu"), out_dir=out_dir)
    best_ckpt = train_summary["best_checkpoint"]

    # 1. Evaluation (validation + test)
    eval_report = evaluate_checkpoint(
        checkpoint_path=best_ckpt,
        df=df,
        cfg=cfg,
        device=torch.device("cpu"),
        out_dir=out_dir,
        evaluate_test=True,
    )
    assert "val" in eval_report["splits"] and "test" in eval_report["splits"]
    assert Path(eval_report["artifacts"]["confusion_matrix_test"]).exists()
    assert Path(eval_report["artifacts"]["report_md"]).exists()
    assert Path(eval_report["artifacts"]["predictions_test"]).exists()

    # 2. PyTorch inference
    sample_img = Path(df[df["split"] == "test"].iloc[0]["path"])
    predictor = BeanDiseasePredictor(best_ckpt, device="cpu")
    pt_pred = predictor.predict_image(sample_img, tta=False)
    assert pt_pred["predicted_class"] in classes
    assert set(pt_pred["probabilities"].keys()) == set(classes)
    assert np.isclose(sum(pt_pred["probabilities"].values()), 1.0, atol=1e-5)

    # 3. ONNX export & numerical parity
    export_summary = export_checkpoint_to_onnx(
        checkpoint_path=best_ckpt,
        out_dir=out_dir,
        benchmark_runs=5,
        benchmark_warmup=2,
    )
    assert export_summary["predictions_match"] is True
    assert export_summary["max_abs_logit_diff"] < 1e-3

    # 4. Standalone scripts/infer_onnx.py (NO PyTorch) parity check
    infer_script = PROJECT_ROOT / "scripts" / "infer_onnx.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(infer_script),
            "--model",
            export_summary["onnx_path"],
            "--labels",
            export_summary["labels_path"],
            "--image",
            str(sample_img),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    onnx_pred = json.loads(proc.stdout)
    assert onnx_pred["predicted_class"] == pt_pred["predicted_class"]
    for cls_name in classes:
        assert np.isclose(
            onnx_pred["probabilities"][cls_name],
            pt_pred["probabilities"][cls_name],
            atol=1e-4,
        )

    # 5. Standalone benchmark flag check
    bench_proc = subprocess.run(
        [
            sys.executable,
            str(infer_script),
            "--model",
            export_summary["onnx_path"],
            "--labels",
            export_summary["labels_path"],
            "--bench",
            "--bench-runs",
            "5",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    bench_data = json.loads(bench_proc.stdout)
    assert bench_data["median_ms"] > 0.0
