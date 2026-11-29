"""Visualization helpers for benchmark results."""

from __future__ import annotations

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from digitlab.modeling import BenchmarkResult


def plot_model_comparison(comparison):
    """Return a bar chart of cross-validation accuracy means and deviations."""
    ordered = comparison.sort_values("cv_accuracy_mean", ascending=True)
    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.barh(
        ordered["model"],
        ordered["cv_accuracy_mean"],
        xerr=ordered["cv_accuracy_std"],
        color="#3178c6",
        edgecolor="white",
        capsize=4,
    )
    axis.set_xlim(0.75, 1.0)
    axis.set_xlabel("Mean 5-fold CV accuracy (training split)")
    axis.set_title("DigitLab model comparison")
    axis.grid(axis="x", linestyle="--", alpha=0.35)
    figure.tight_layout()
    return figure


def plot_confusion_matrix(result: BenchmarkResult):
    """Return a labeled 10-class confusion matrix for the holdout predictions."""
    matrix = confusion_matrix(result.y_test, result.y_pred, labels=list(range(10)))
    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    display = ConfusionMatrixDisplay(matrix, display_labels=list(range(10)))
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
    axis.set_title(f"Holdout confusion matrix — {result.best_model_name}")
    figure.tight_layout()
    return figure
