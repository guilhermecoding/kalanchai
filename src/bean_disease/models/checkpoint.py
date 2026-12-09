"""Safe PyTorch checkpoint serialization and deserialization (compatible with PyTorch >= 2.6)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch

from bean_disease.utils import to_native


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically save a checkpoint with NumPy/Path metadata sanitized to native Python types."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    # Preserve raw tensor state dicts intact while converting metadata to native Python types
    tensor_keys = {"state_dict", "optimizer_state", "scheduler_state", "scaler_state"}
    sanitized: dict[str, Any] = {}
    for key, value in payload.items():
        if key in tensor_keys:
            sanitized[key] = value
        else:
            sanitized[key] = to_native(value)

    torch.save(sanitized, tmp_path)
    tmp_path.replace(target)
    return target


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint safely across PyTorch 2.2 - 2.7+ (explicitly handling weights_only)."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint not found: {src}")

    load_kwargs: dict[str, Any] = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False

    checkpoint = torch.load(src, **load_kwargs)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint format in {src}: missing 'state_dict' key.")
    return checkpoint
