"""Unit and integration tests for configuration, dataset inspection, deduplication, and transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from bean_disease.config import ExperimentConfig
from bean_disease.data import (
    build_dataset_index,
    build_eval_transform,
    build_train_transform,
    preprocess_pil_numpy,
)


def _create_synthetic_rgb(path: Path, seed: int, size: tuple[int, int] = (128, 128), color_bias=(0, 0, 0)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 200, size=(size[1], size[0], 3), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(arr[:, :, c].astype(np.int32) + color_bias[c], 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        ExperimentConfig(arch="unsupported_cnn")
    with pytest.raises(ValueError):
        ExperimentConfig(eval_resize_mode="invalid_mode")
    with pytest.raises(ValueError):
        ExperimentConfig(val_frac=0.6, test_frac=0.5)


def test_dataset_index_detects_corruption_and_prevents_leakage(tmp_path: Path) -> None:
    root = tmp_path / "ibean_mock"
    classes = ["angular_leaf_spot", "bean_rust", "healthy"]

    # Create pre-split valid images
    seed = 0
    for split, count_per_class in (("train", 4), ("val", 2), ("test", 2)):
        for c_idx, cls_name in enumerate(classes):
            bias = (c_idx * 30, 20, 10)
            for i in range(count_per_class):
                seed += 1
                _create_synthetic_rgb(root / split / cls_name / f"img_{i}.png", seed=seed, color_bias=bias)

    # Inject a corrupted image file
    corrupt_path = root / "train" / "healthy" / "broken.jpg"
    corrupt_path.write_bytes(b"not-a-valid-jpeg-stream")

    # Inject exact cross-split duplicate (copy a train image into test)
    train_src = root / "train" / "bean_rust" / "img_0.png"
    leaked_test = root / "test" / "bean_rust" / "leaked_copy.png"
    leaked_test.write_bytes(train_src.read_bytes())

    # Inject conflicting label duplicate (same bytes under two different classes)
    conflict_bytes = (root / "train" / "healthy" / "img_0.png").read_bytes()
    (root / "train" / "angular_leaf_spot" / "conflict.png").write_bytes(conflict_bytes)

    cfg = ExperimentConfig(
        dataset_source="local",
        data_root=str(root),
        drop_cross_split_dupes=True,
        check_near_duplicates=True,
    )
    df, found_classes, report = build_dataset_index(root=root, cfg=cfg, out_dir=tmp_path / "out")

    assert found_classes == classes
    assert report["corrupted_images_count"] == 1
    assert report["conflicting_label_rows_removed"] == 2
    assert report["cross_split_exact_dupes_removed"] == 1
    # Verify zero MD5 overlap between train, val, and test
    train_md5 = set(df[df["split"] == "train"]["md5"])
    val_md5 = set(df[df["split"] == "val"]["md5"])
    test_md5 = set(df[df["split"] == "test"]["md5"])
    assert train_md5.isdisjoint(val_md5)
    assert train_md5.isdisjoint(test_md5)
    assert val_md5.isdisjoint(test_md5)
    assert (tmp_path / "out" / "index.csv").exists()
    assert (tmp_path / "out" / "dataset_report.json").exists()


def test_eval_transform_matches_numpy_preprocessor_parity() -> None:
    rng = np.random.default_rng(123)
    img = Image.fromarray(rng.integers(0, 255, size=(200, 180, 3), dtype=np.uint8), mode="RGB")

    for mode in ("direct", "center_crop"):
        cfg = ExperimentConfig(img_size=128, eval_resize_mode=mode, resize_eval=160)
        torch_tf = build_eval_transform(cfg)
        torch_arr = torch_tf(img).unsqueeze(0).numpy()
        numpy_arr = preprocess_pil_numpy(
            img=img,
            img_size=cfg.img_size,
            eval_resize_mode=cfg.eval_resize_mode,
            resize_eval=cfg.resize_eval,
            mean=cfg.mean,
            std=cfg.std,
        )
        assert torch_arr.shape == numpy_arr.shape == (1, 3, 128, 128)
        assert np.allclose(torch_arr, numpy_arr, atol=1e-5)


def test_train_transform_preserves_shape_and_dtype() -> None:
    cfg = ExperimentConfig(img_size=128, rotation_degrees=20.0, crop_scale_min=0.7)
    train_tf = build_train_transform(cfg)
    img = Image.fromarray(np.full((160, 160, 3), 120, dtype=np.uint8), mode="RGB")
    out = train_tf(img)
    assert tuple(out.shape) == (3, 128, 128)
    assert np.isfinite(out.numpy()).all()
