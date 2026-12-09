"""CLI entry point to split originals (leakage-free) and generate train-only augmented images + QC grid."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.augmentation import generate_train_augmented_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate color-preserving train-only augmented Kalanchoe dataset.")
    parser.add_argument("--config", default="configs/kalanchoe_augmentation.yaml")
    args = parser.parse_args()
    report = generate_train_augmented_dataset(args.config)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
