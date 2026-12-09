"""CLI entry point to evaluate a trained checkpoint on validation and test splits."""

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
from bean_disease.evaluation import evaluate_checkpoint
from bean_disease.utils import get_device, seed_everything, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained bean disease CNN checkpoint.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML/JSON config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained best.pt checkpoint.")
    parser.add_argument("--dataset-source", type=str, default=None, help="ibean_official | huggingface | kaggle | local")
    parser.add_argument("--data-root", type=str, default=None, help="Local dataset directory.")
    parser.add_argument("--data-dir", type=str, default=None, help="Download target directory.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for evaluation artifacts.")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'.")
    parser.add_argument("--val-only", action="store_true", help="Evaluate only on validation split (keep test sealed).")
    parser.add_argument("--tta", action="store_true", help="Force 3-view Test-Time Augmentation.")
    parser.add_argument("--no-tta", action="store_true", help="Force single-view evaluation (matches ONNX export).")
    parser.add_argument("--auto-select-tta", action="store_true", help="Choose TTA strictly using validation macro-F1.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Cap val samples (smoke tests).")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Cap test samples (smoke tests).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tta and args.no_tta:
        raise ValueError("Cannot specify both --tta and --no-tta.")

    overrides = {
        "dataset_source": args.dataset_source,
        "data_root": args.data_root,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "max_val_samples": args.max_val_samples,
        "max_test_samples": args.max_test_samples,
    }
    cfg = ExperimentConfig.load(args.config, overrides=overrides)
    out_dir = Path(cfg.out_dir)
    setup_logging(out_dir / "evaluate.log")
    seed_everything(cfg.seed)
    device = get_device(args.device)

    dataset_root = resolve_dataset_root(cfg)
    df, _, _ = build_dataset_index(root=dataset_root, cfg=cfg, out_dir=None, show_progress=False)

    tta_override = True if args.tta else (False if args.no_tta else None)
    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        df=df,
        cfg=cfg,
        device=device,
        out_dir=out_dir,
        evaluate_test=not args.val_only,
        tta_override=tta_override,
        auto_select_tta=True if args.auto_select_tta else None,
    )
    print(json.dumps(
        {
            "arch": report["arch"],
            "checkpoint_epoch": report["checkpoint_epoch"],
            "tta_used": report["tta_used"],
            "splits": {
                k: {m: v[m] for m in ("num_samples", "accuracy", "macro_precision", "macro_recall", "macro_f1")}
                for k, v in report["splits"].items()
            },
            "diagnostics": report["diagnostics"],
            "report_md": report["artifacts"]["report_md"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
