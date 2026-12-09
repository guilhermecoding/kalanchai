"""Dataset acquisition for official Makerere AI Lab iBean and supported mirrors."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from bean_disease.config import ExperimentConfig

logger = logging.getLogger("bean_disease")

# Official AI-Lab-Makerere iBean Google Cloud Storage archives (TFDS beans source)
IBEAN_GCS_URLS: dict[str, str] = {
    "train": "https://storage.googleapis.com/ibeans/train.zip",
    "val": "https://storage.googleapis.com/ibeans/validation.zip",
    "test": "https://storage.googleapis.com/ibeans/test.zip",
}

IBEAN_HF_DATASET = "AI-Lab-Makerere/beans"
IBEAN_LABEL_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]


def _dir_has_images(directory: Path) -> bool:
    if not directory.exists():
        return False
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return any(p.is_file() and p.suffix.lower() in exts for p in directory.rglob("*"))


def _download_file(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "bean-disease-ai/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as response, open(dest, "wb") as out_f:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out_f.write(chunk)


def download_ibean_gcs(target_dir: Path, force: bool = False) -> Path:
    """Download and extract official iBean ZIP archives from Google Cloud Storage."""
    target_dir = Path(target_dir)
    if not force and all(_dir_has_images(target_dir / s) for s in ("train", "val", "test")):
        logger.info("Using existing iBean directory at %s", target_dir)
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = target_dir / "_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)

    for split_name, url in IBEAN_GCS_URLS.items():
        zip_path = archive_dir / f"{split_name}.zip"
        logger.info("Downloading official iBean '%s' split from %s", split_name, url)
        _download_file(url, zip_path)
        split_out = target_dir / split_name
        split_out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(split_out)
        zip_path.unlink(missing_ok=True)

    try:
        archive_dir.rmdir()
    except OSError:
        pass

    return target_dir


def download_ibean_huggingface(target_dir: Path, force: bool = False) -> Path:
    """Download official Makerere iBean splits via Hugging Face `AI-Lab-Makerere/beans`."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face fallback requires the `datasets` package. "
            "Install it with: pip install datasets"
        ) from exc

    target_dir = Path(target_dir)
    if not force and all(_dir_has_images(target_dir / s) for s in ("train", "val", "test")):
        logger.info("Using existing Hugging Face iBean export at %s", target_dir)
        return target_dir

    logger.info("Loading official iBean splits from Hugging Face (%s)...", IBEAN_HF_DATASET)
    ds_dict = load_dataset(IBEAN_HF_DATASET)
    split_map = {"train": "train", "validation": "val", "test": "test"}

    for hf_split, local_split in split_map.items():
        if hf_split not in ds_dict:
            continue
        split_ds = ds_dict[hf_split]
        label_feature = split_ds.features.get("labels")
        label_names = getattr(label_feature, "names", IBEAN_LABEL_NAMES)

        for idx, record in enumerate(split_ds):
            label_idx = int(record["labels"])
            class_name = label_names[label_idx]
            out_dir = target_dir / local_split / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            img = record["image"]
            out_path = out_dir / f"{class_name}_{local_split}_{idx:04d}.jpg"
            img.convert("RGB").save(out_path, format="JPEG", quality=95)

    logger.info("Saved official iBean dataset to %s", target_dir)
    return target_dir


def download_kaggle_mirror(kaggle_slug: str) -> Path:
    """Download legacy Kaggle repackaged dataset using kagglehub."""
    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "Kaggle download requires `kagglehub`. Install it with: pip install kagglehub"
        ) from exc

    logger.warning(
        "Using Kaggle mirror '%s'. Note that this repackaged mirror may differ from the "
        "official Makerere AI Lab iBean counts (1,034 train / 133 val / 128 test).",
        kaggle_slug,
    )
    return Path(kagglehub.dataset_download(kaggle_slug))


def resolve_dataset_root(cfg: ExperimentConfig, force_download: bool = False) -> Path:
    """Resolve or download the dataset directory according to ExperimentConfig."""
    if cfg.data_root is not None:
        root = Path(cfg.data_root)
        if not root.exists():
            raise FileNotFoundError(f"Configured data_root does not exist: {root}")
        logger.info("Using local dataset directory: %s", root)
        return root

    if cfg.dataset_source == "local":
        root = Path(cfg.data_dir)
        if not root.exists() or not _dir_has_images(root):
            raise FileNotFoundError(
                f"dataset_source='local' selected, but no images were found in {root}. "
                "Provide --data-root or place the dataset under data_dir."
            )
        return root

    target = Path(cfg.data_dir)
    if cfg.dataset_source == "ibean_official":
        if not force_download and _dir_has_images(target):
            logger.info("Using existing dataset at %s", target)
            return target
        try:
            return download_ibean_gcs(target, force=force_download)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, zipfile.BadZipFile) as err:
            logger.warning(
                "Official GCS iBean download failed (%s). Falling back to Hugging Face '%s'.",
                err,
                IBEAN_HF_DATASET,
            )
            return download_ibean_huggingface(target, force=force_download)

    if cfg.dataset_source == "huggingface":
        return download_ibean_huggingface(target, force=force_download)

    if cfg.dataset_source == "kaggle":
        return download_kaggle_mirror(cfg.kaggle_slug)

    raise ValueError(f"Unhandled dataset_source: {cfg.dataset_source!r}")
