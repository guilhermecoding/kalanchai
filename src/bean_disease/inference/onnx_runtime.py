"""ONNX model export, PyTorch vs. ONNX Runtime numerical parity validation, and CPU benchmarking."""

from __future__ import annotations

import copy
import inspect
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from bean_disease.config import ExperimentConfig
from bean_disease.models import build_model, load_checkpoint
from bean_disease.utils import write_json

logger = logging.getLogger("bean_disease")


def _benchmark_callable(fn: Callable[[], Any], runs: int = 50, warmup: int = 10) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        timings_ms.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(timings_ms)), float(np.percentile(timings_ms, 90))


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    onnx_filename: str | None = None,
    opset_version: int = 18,
    verify_batch: torch.Tensor | None = None,
    parity_tol: float = 1e-3,
    benchmark_runs: int = 50,
    benchmark_warmup: int = 10,
) -> dict[str, Any]:
    """Export a trained `.pt` checkpoint to ONNX + `labels.json`, verifying numerical parity."""
    import onnxruntime as ort

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    classes: list[str] = list(ckpt["classes"])
    raw_cfg = dict(ckpt.get("config", {}))
    cfg = ExperimentConfig.from_dict(raw_cfg) if raw_cfg else ExperimentConfig()
    arch = str(ckpt.get("arch", cfg.arch))
    ckpt_epoch = int(ckpt.get("epoch", -1))

    model = build_model(
        arch=arch,
        num_classes=len(classes),
        pretrained=False,
        dropout=cfg.dropout,
    )
    model.load_state_dict(ckpt["state_dict"])
    model_cpu = copy.deepcopy(model).float().cpu().eval()

    filename = onnx_filename or f"{arch}_beans.onnx"
    onnx_path = out_path / filename
    dummy = torch.randn(1, 3, cfg.img_size, cfg.img_size, dtype=torch.float32)

    io_names = {"input_names": ["input"], "output_names": ["logits"]}
    exporter_used = "dynamo"
    export_sig = inspect.signature(torch.onnx.export).parameters

    try:
        if "dynamo" not in export_sig or not hasattr(torch, "export"):
            raise RuntimeError("Dynamo ONNX exporter is not supported in this PyTorch version.")
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(onnx_path),
            **io_names,
            opset_version=opset_version,
            dynamo=True,
            external_data=False,
            dynamic_shapes=({0: torch.export.Dim.AUTO},),
        )
    except Exception as err:
        exporter_used = f"legacy_torchscript ({type(err).__name__})"
        logger.warning("Dynamo ONNX export unavailable (%s); falling back to legacy exporter.", err)
        legacy_kwargs: dict[str, Any] = {"dynamo": False} if "dynamo" in export_sig else {}
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(onnx_path),
            **io_names,
            opset_version=min(opset_version, 17),
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            **legacy_kwargs,
        )

    labels_meta = {
        "arch": arch,
        "classes": classes,
        "img_size": int(cfg.img_size),
        "eval_resize_mode": cfg.eval_resize_mode,
        "resize_eval": int(cfg.resize_eval),
        "mean": list(cfg.mean),
        "std": list(cfg.std),
        "input_name": "input",
        "output_name": "logits",
        "checkpoint_epoch": ckpt_epoch,
    }
    labels_path = write_json(out_path / "labels.json", labels_meta)

    # Validate PyTorch CPU vs ONNX Runtime parity
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if verify_batch is None:
        verify_batch = torch.randn(4, 3, cfg.img_size, cfg.img_size, dtype=torch.float32)
    else:
        verify_batch = verify_batch.float().cpu()

    with torch.no_grad():
        torch_logits = model_cpu(verify_batch).numpy()
    ort_logits = session.run(None, {"input": verify_batch.numpy()})[0]
    max_abs_diff = float(np.abs(torch_logits - ort_logits).max())
    predictions_match = bool((torch_logits.argmax(axis=1) == ort_logits.argmax(axis=1)).all())

    if max_abs_diff >= parity_tol:
        raise RuntimeError(
            f"ONNX numerical parity check failed: max |delta logit| = {max_abs_diff:.4e} "
            f"(tolerance={parity_tol:.4e})."
        )

    # CPU latency benchmark (batch=1, single-view)
    x1_np = dummy.numpy()
    with torch.no_grad():
        torch_med, torch_p90 = _benchmark_callable(
            lambda: model_cpu(dummy),
            runs=benchmark_runs,
            warmup=benchmark_warmup,
        )
    ort_med, ort_p90 = _benchmark_callable(
        lambda: session.run(None, {"input": x1_np}),
        runs=benchmark_runs,
        warmup=benchmark_warmup,
    )

    summary = {
        "arch": arch,
        "exporter_used": exporter_used,
        "onnx_path": str(onnx_path.resolve()),
        "labels_path": str(labels_path.resolve()),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 3),
        "parity_batch_size": int(verify_batch.shape[0]),
        "max_abs_logit_diff": max_abs_diff,
        "predictions_match": predictions_match,
        "latency_cpu_batch1": {
            "torch_ms_median": round(torch_med, 3),
            "torch_ms_p90": round(torch_p90, 3),
            "ort_ms_median": round(ort_med, 3),
            "ort_ms_p90": round(ort_p90, 3),
            "cpu_threads": int(torch.get_num_threads()),
        },
    }
    write_json(out_path / "export_summary.json", summary)
    logger.info(
        "Exported ONNX (%.2f MB) | max |d_logit|=%.2e | ORT median=%.2f ms (p90=%.2f ms)",
        summary["onnx_size_mb"],
        max_abs_diff,
        ort_med,
        ort_p90,
    )
    return summary
