"""Scientific evaluation, confusion matrix plotting, error analysis, and reporting."""

from bean_disease.evaluation.evaluator import (
    evaluate_checkpoint,
    plot_confusion_matrix,
    predict_loader,
)

__all__ = ["evaluate_checkpoint", "plot_confusion_matrix", "predict_loader"]
