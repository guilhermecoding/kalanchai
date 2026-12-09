"""CLI for Kalanchoe YOLO/COCO annotation status, assisted proposal export, and supervised YOLO training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.annotations import ensure_yolo_dataset_structure, summarize_yolo_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage YOLO/COCO per-flower annotations and training.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Inspect current YOLO/COCO annotation counts and training readiness.")
    p_train = sub.add_parser("train", help="Train a supervised YOLOv8 detector once sufficient boxes are annotated.")
    p_train.add_argument("--model", type=str, default="yolov8n.pt", help="Ultralytics YOLO base weights.")
    p_train.add_argument("--epochs", type=int, default=50)
    p_train.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = ensure_yolo_dataset_structure("data/kalanchoe/yolo_dataset")
    summary = summarize_yolo_annotations(root)

    if args.cmd == "status":
        print(json.dumps(summary, indent=2))
        return

    if args.cmd == "train":
        if not summary["ready_for_supervised_yolo_training"]:
            print(
                json.dumps(
                    {
                        "status": "blocked_insufficient_manual_annotations",
                        "message": (
                            f"Found {summary['annotated_images_total']} manually annotated images "
                            f"(val={summary['annotated_images_by_split']['val']}). "
                            f"At least {summary['recommended_minimum_annotated_images']} annotated images "
                            "(including >= 10 val) are required before training supervised YOLO."
                        ),
                        "summary": summary,
                    },
                    indent=2,
                )
            )
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("Install ultralytics first: pip install ultralytics")
        yolo = YOLO(args.model)
        yolo.train(
            data=summary["data_yaml"],
            epochs=args.epochs,
            imgsz=args.imgsz,
            project="outputs/kalanchoe/yolo_runs",
            name="kalanchoe_detector",
        )


if __name__ == "__main__":
    main()
