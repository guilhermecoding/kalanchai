"""Modular CNN architectures, parameter grouping, and checkpoint utilities."""

from bean_disease.models.checkpoint import load_checkpoint, save_checkpoint
from bean_disease.models.factory import (
    ARCHITECTURE_INFO,
    build_model,
    build_parameter_groups,
    count_parameters,
    get_head_module,
    set_backbone_trainable,
)

__all__ = [
    "ARCHITECTURE_INFO",
    "build_model",
    "build_parameter_groups",
    "count_parameters",
    "get_head_module",
    "load_checkpoint",
    "save_checkpoint",
    "set_backbone_trainable",
]
