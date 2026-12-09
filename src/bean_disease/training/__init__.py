"""Training pipeline, LR scheduling, checkpointing, and curve plotting."""

from bean_disease.training.trainer import plot_training_curves, train_model

__all__ = ["plot_training_curves", "train_model"]
