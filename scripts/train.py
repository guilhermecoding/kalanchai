"""CLI entry point to train or resume a bean disease classification model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_dataset_index, resolve_dataset_root
from bean_disease.training import train_model
from bean_disease.utils import get_device, seed_everything, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN model for bean leaf disease classification.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML/JSON config.")
    parser.add_argument("--dataset-source", type=str, default=None, help="ibean_official | huggingface | kaggle | local")
    parser.add_argument("--data-root", type=str, default=None, help="Local dataset directory.")
    parser.add_argument("--data-dir", type=str, default=None, help="Download target directory.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for run artifacts.")
    parser.add_argument("--arch", type=str, default=None, help="CNN architecture name.")
    parser.add_argument("--epochs", type=int, default=None, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--img-size", type=int, default=None, help="Input image resolution.")
    parser.add_argument("--lr-backbone", type=float, default=None, help="Backbone learning rate.")
    parser.add_argument("--lr-head", type=float, default=None, help="Classifier head learning rate.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Cap train samples (for smoke tests).")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Cap val samples (for smoke tests).")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Cap test samples (for smoke tests).")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to last.pt checkpoint to resume interrupted training (or 'auto' to use out_dir/last.pt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "dataset_source": args.dataset_source,
        "data_root": args.data_root,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "arch": args.arch,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "img_size": args.img_size,
        "lr_backbone": args.lr_backbone,
        "lr_head": args.lr_head,
        "seed": args.seed,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "max_test_samples": args.max_test_samples,
    }
    if args.no_pretrained:
        overrides["pretrained"] = False
    if args.no_amp:
        overrides["use_amp"] = False

    cfg = ExperimentConfig.load(args.config, overrides=overrides)
    out_dir = Path(cfg.out_dir)
    logger = setup_logging(out_dir / "train.log")
    seed_everything(cfg.seed)
    device = get_device(args.device)

    dataset_root = resolve_dataset_root(cfg)
    df, classes, _ = build_dataset_index(
        root=dataset_root,
        cfg=cfg,
        out_dir=out_dir,
        show_progress=True,
    )

    resume_path: Path | None = None
    if args.resume is not None:
        if args.resume.lower() == "auto":
            candidate = out_dir / "last.pt"
            if candidate.exists():
                resume_path = candidate
            else:
                logger.info("--resume auto specified, but %s does not exist. Starting fresh.", candidate)
        else:
            resume_path = Path(args.resume)

    summary = train_model(
        df=df,
        classes=classes,
        cfg=cfg,
        device=device,
        out_dir=out_dir,
        resume_from=resume_path,
        show_progress=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
