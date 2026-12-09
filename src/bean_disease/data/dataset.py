"""PyTorch Dataset and deterministic DataLoader builders for bean leaf images."""

from __future__ import annotations

import random
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from bean_disease.config import ExperimentConfig
from bean_disease.data.transforms import build_eval_transform, build_train_transform


class BeanDataset(Dataset):
    """Lazy-loading RGB image dataset backed by an indexed DataFrame."""

    def __init__(self, frame: pd.DataFrame, transform: Callable) -> None:
        self.paths = frame["path"].tolist()
        self.labels = frame["y"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = self.paths[index]
        with Image.open(path) as img:
            tensor = self.transform(img)
        return tensor, self.labels[index]


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_class_weights(train_frame: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights for imbalanced datasets."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for y_val, cnt in train_frame["y"].value_counts().items():
        counts[int(y_val)] = float(cnt)
    if np.any(counts <= 0):
        raise ValueError(f"One or more classes have zero training samples: {counts.tolist()}")
    inv = counts.sum() / (num_classes * counts)
    return torch.tensor(inv, dtype=torch.float32)


def make_dataloaders(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, DataLoader]:
    """Construct train, val, and test DataLoaders with reproducible worker seeding."""
    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)
    num_workers = cfg.resolved_num_workers()
    pin_memory = device.type == "cuda"

    loaders: dict[str, DataLoader] = {}
    for split_name, tf, is_train in (
        ("train", train_tf, True),
        ("val", eval_tf, False),
        ("test", eval_tf, False),
    ):
        split_df = df[df["split"] == split_name].reset_index(drop=True)
        dataset = BeanDataset(split_df, transform=tf)
        # Drop the trailing batch only if it would have size 1 (which breaks BatchNorm in train mode).
        drop_last = bool(
            is_train and len(dataset) > cfg.batch_size and (len(dataset) % cfg.batch_size == 1)
        )
        generator = torch.Generator()
        generator.manual_seed(cfg.seed)
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=min(cfg.batch_size, max(1, len(dataset))),
            shuffle=is_train,
            drop_last=drop_last,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory,
            worker_init_fn=_seed_worker,
            generator=generator,
        )
    return loaders
