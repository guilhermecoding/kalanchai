"""CLI script to download, inspect, validate, and index the iBean dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_dataset_index, resolve_dataset_root
from bean_disease.utils import seed_everything, setup_logging


def save_sample_grid(df, out_path: Path, seed: int, per_class: int = 4) -> None:
    """Save a visual grid showing sample training images per class."""
    train_df = df[df["split"] == "train"]
    if train_df.empty:
        return
    sampled = train_df.sample(frac=1.0, random_state=seed).groupby("label", sort=True).head(per_class)
    paths = sampled["path"].tolist()
    titles = sampled["label"].tolist()
    ncols = per_class
    nrows = max(1, -(-len(paths) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.4, nrows * 2.4), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, path, title in zip(axes.flat, paths, titles):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((256, 256))
            ax.imshow(im)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download, inspect, and index the iBean dataset.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML/JSON config.")
    parser.add_argument("--dataset-source", type=str, default=None, help="ibean_official | huggingface | kaggle | local")
    parser.add_argument("--data-root", type=str, default=None, help="Existing local dataset folder.")
    parser.add_argument("--data-dir", type=str, default=None, help="Target directory for dataset download.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for index.csv and dataset_report.json.")
    parser.add_argument("--force-download", action="store_true", help="Re-download dataset even if files exist.")
    parser.add_argument("--no-grid", action="store_true", help="Skip saving sample image grid.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "dataset_source": args.dataset_source,
        "data_root": args.data_root,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
    }
    cfg = ExperimentConfig.load(args.config, overrides=overrides)
    out_dir = Path(cfg.out_dir)
    logger = setup_logging(out_dir / "inspect_dataset.log")
    seed_everything(cfg.seed)

    dataset_root = resolve_dataset_root(cfg, force_download=args.force_download)
    df, classes, report = build_dataset_index(
        root=dataset_root,
        cfg=cfg,
        out_dir=out_dir,
        show_progress=True,
    )

    if not args.no_grid:
        save_sample_grid(df, out_dir / "dataset_samples.png", seed=cfg.seed)

    logger.info("Indexed %d valid images across %d classes: %s", len(df), len(classes), classes)
    print(json.dumps(
        {
            "dataset_root": report["dataset_root"],
            "classes": report["classes"],
            "split_counts": report["split_counts"],
            "class_counts_by_split": report["class_counts_by_split"],
            "corrupted_images_count": report["corrupted_images_count"],
            "intra_split_exact_dupes_removed": report["intra_split_exact_dupes_removed"],
            "cross_split_exact_dupes_removed": report["cross_split_exact_dupes_removed"],
            "near_duplicate_pairs_detected": report["near_duplicate_pairs_detected"],
            "train_imbalance_ratio": report["train_imbalance_ratio"],
            "image_dimensions": report["image_dimensions"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
