"""CLI to export a trained PyTorch checkpoint to ONNX and verify CPU runtime parity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.inference import export_checkpoint_to_onnx
from bean_disease.utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained PyTorch checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained best.pt checkpoint.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to checkpoint parent).")
    parser.add_argument("--filename", type=str, default=None, help="Custom ONNX filename.")
    parser.add_argument("--opset", type=int, default=18, help="Target ONNX opset version.")
    parser.add_argument("--bench-runs", type=int, default=50, help="Timed iterations for CPU benchmark.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    setup_logging(out_dir / "export_onnx.log")

    summary = export_checkpoint_to_onnx(
        checkpoint_path=ckpt_path,
        out_dir=out_dir,
        onnx_filename=args.filename,
        opset_version=args.opset,
        benchmark_runs=args.bench_runs,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
