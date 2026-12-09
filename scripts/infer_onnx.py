"""Standalone ONNX Runtime inference and benchmark script (NO PyTorch dependency).

Requires only: numpy, Pillow, onnxruntime.
Designed for lightweight deployment on CPUs, laptops, and edge devices (e.g., Raspberry Pi).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def preprocess_image(
    img: Image.Image,
    img_size: int,
    eval_resize_mode: str,
    resize_eval: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Apply exact validation-parity RGB preprocessing returning float32 NCHW array."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    if eval_resize_mode == "direct":
        rgb = rgb.resize((img_size, img_size), resample=Image.Resampling.BILINEAR)
    elif eval_resize_mode == "center_crop":
        w, h = rgb.size
        if w <= h:
            new_w = resize_eval
            new_h = int(resize_eval * h / w)
        else:
            new_h = resize_eval
            new_w = int(resize_eval * w / h)
        rgb = rgb.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        left = int(round((new_w - img_size) / 2.0))
        top = int(round((new_h - img_size) / 2.0))
        rgb = rgb.crop((left, top, left + img_size, top + img_size))
    else:
        raise ValueError(f"Unsupported eval_resize_mode in labels.json: {eval_resize_mode!r}")

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def load_metadata(labels_path: Path) -> dict[str, Any]:
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    # Support both new schema (`img_size`, `eval_resize_mode`, `resize_eval`) and legacy (`crop`, `resize`)
    if "img_size" not in meta and "crop" in meta:
        meta["img_size"] = int(meta["crop"])
    if "resize_eval" not in meta and "resize" in meta:
        meta["resize_eval"] = int(meta["resize"])
    meta.setdefault("eval_resize_mode", "center_crop" if "crop" in meta else "direct")
    meta.setdefault("resize_eval", 256)
    meta.setdefault("input_name", "input")
    return meta


def predict_single_image(
    session: ort.InferenceSession,
    meta: dict[str, Any],
    image_path: Path,
    tta: bool = False,
) -> dict[str, Any]:
    with Image.open(image_path) as img:
        x = preprocess_image(
            img=img,
            img_size=int(meta["img_size"]),
            eval_resize_mode=str(meta["eval_resize_mode"]),
            resize_eval=int(meta["resize_eval"]),
            mean=meta["mean"],
            std=meta["std"],
        )

    views = [x, x[:, :, :, ::-1].copy(), x[:, :, ::-1, :].copy()] if tta else [x]
    input_name = str(meta["input_name"])
    prob_views = [softmax(session.run(None, {input_name: v})[0])[0] for v in views]
    probs = np.mean(prob_views, axis=0)

    classes: list[str] = list(meta["classes"])
    ranked = sorted(zip(classes, probs.tolist()), key=lambda item: item[1], reverse=True)
    top_class, top_conf = ranked[0]
    return {
        "image_path": str(image_path.resolve()),
        "predicted_class": top_class,
        "confidence": float(top_conf),
        "probabilities": {c: float(p) for c, p in ranked},
        "tta_used": bool(tta),
        "runtime": "onnxruntime",
    }


def benchmark_session(
    session: ort.InferenceSession,
    meta: dict[str, Any],
    runs: int = 100,
    warmup: int = 20,
) -> dict[str, Any]:
    img_size = int(meta["img_size"])
    input_name = str(meta["input_name"])
    dummy = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {input_name: dummy})

    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        timings_ms.append((time.perf_counter() - t0) * 1e3)

    return {
        "runs": runs,
        "warmup": warmup,
        "img_size": img_size,
        "median_ms": round(float(np.median(timings_ms)), 3),
        "p90_ms": round(float(np.percentile(timings_ms, 90)), 3),
        "mean_ms": round(float(np.mean(timings_ms)), 3),
        "providers": session.get_providers(),
    }


def _print_result(result: dict[str, Any]) -> None:
    print(f"\nImage: {result['image_path']}")
    print(f"Predicted class : {result['predicted_class']} ({result['confidence'] * 100:.2f}%)")
    print("Class probabilities:")
    for cls_name, prob in result["probabilities"].items():
        bar = "#" * int(round(prob * 25))
        print(f"  - {cls_name:<20s}: {prob * 100:6.2f}%  {bar}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone ONNX Runtime inference for bean leaf disease.")
    parser.add_argument("--model", type=str, required=True, help="Path to exported .onnx model file.")
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Path to labels.json (defaults to sibling labels.json next to --model).",
    )
    parser.add_argument("--image", type=str, default=None, help="Path to an image file or directory of images.")
    parser.add_argument("--tta", action="store_true", help="Enable 3-view Test-Time Augmentation.")
    parser.add_argument("--bench", action="store_true", help="Run CPU latency benchmark (batch=1).")
    parser.add_argument("--bench-runs", type=int, default=100, help="Number of timed benchmark iterations.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    labels_path = Path(args.labels) if args.labels else model_path.parent / "labels.json"
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"labels.json not found: {labels_path}")

    meta = load_metadata(labels_path)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    if args.bench:
        bench_res = benchmark_session(session, meta, runs=args.bench_runs)
        print(json.dumps(bench_res, indent=2))
        if not args.image:
            return

    if not args.image:
        raise ValueError("Provide --image <path> or --bench.")

    target = Path(args.image)
    if target.is_dir():
        files = [
            p for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
        ]
        if not files:
            raise RuntimeError(f"No supported image files found in {target}")
        results = [predict_single_image(session, meta, p, tta=args.tta) for p in files]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for item in results:
                _print_result(item)
    else:
        if not target.exists():
            raise FileNotFoundError(f"Image not found: {target}")
        result = predict_single_image(session, meta, target, tta=args.tta)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            _print_result(result)


if __name__ == "__main__":
    main()
