from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: Sequence[str],
    output_path: Path,
    title: str = "Validation Confusion Matrix",
) -> None:
    """Save an annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")

    n_classes = len(labels)
    ax.set_xticks(range(n_classes), list(labels))
    ax.set_yticks(range(n_classes), list(labels))
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)

    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_learning_curves(
    history: pd.DataFrame,
    best_epoch: int,
    figures_dir: Path,
    title_prefix: str = "Model",
) -> None:
    """Save training and validation learning curves for loss, accuracy, and macro F1."""
    for metric in ("loss", "accuracy", "macro_f1"):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history["epoch"], history[f"train_{metric}"], label="Training")
        ax.plot(history["epoch"], history[f"val_{metric}"], label="Validation")
        ax.axvline(
            best_epoch,
            linestyle="--",
            color="gray",
            label=f"Best epoch: {best_epoch}",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"{title_prefix} — {metric.replace('_', ' ').title()}")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures_dir / f"{metric}_curve.png", dpi=300)
        plt.close(fig)


def plot_per_class_f1(
    report: dict[str, dict[str, float]],
    labels: Sequence[str],
    output_path: Path,
    title: str = "Per-class Validation F1",
) -> None:
    """Save a bar chart of per-class F1 scores."""
    fig, ax = plt.subplots(figsize=(7, 5))
    scores = [report[label]["f1-score"] for label in labels]
    bars = ax.bar(list(labels), scores)
    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 score")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_reliability_diagram(
    calibration_bins: pd.DataFrame,
    ece: float,
    output_path: Path,
) -> None:
    """Save a reliability diagram comparing predicted confidence to observed accuracy."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.scatter(
        calibration_bins["mean_confidence"],
        calibration_bins["accuracy"],
        s=50,
        label="Observed calibration",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"Reliability Diagram — ECE: {ece:.4f}")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_risk_coverage_curve(
    risk_coverage: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a confidence-based risk-coverage curve."""
    valid = risk_coverage.dropna(subset=["selective_risk"]).sort_values("coverage")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(valid["coverage"], valid["selective_risk"])
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk")
    ax.set_title("Confidence-Based Risk-Coverage Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
