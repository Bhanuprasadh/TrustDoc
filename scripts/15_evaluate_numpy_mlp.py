import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from trustdoc.models.numpy_nn.losses import cross_entropy
from trustdoc.models.numpy_nn.mlp import NumpyMLP

CONFIG = Path("configs/experiments/numpy_mlp_baseline.yaml")

LABELS = ["header", "question", "answer", "other"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # Load validation data.
    with np.load(root / "validation_scaled.npz") as data:
        x = data["X"]
        y = data["y"]
        document_ids = data["document_ids"]
        entity_ids = data["entity_ids"]

    # Restore the best checkpoint.
    model = NumpyMLP(**config["model"])

    with np.load(output / "best_model.npz") as checkpoint:
        if set(checkpoint.files) != set(model.params):
            raise ValueError("Checkpoint keys do not match")

        for name, parameter in model.params.items():
            weights = checkpoint[name]

            if weights.shape != parameter.shape:
                raise ValueError(f"Checkpoint shape mismatch: {name}")

            if not np.isfinite(weights).all():
                raise ValueError(f"Invalid checkpoint values: {name}")

            model.params[name] = weights.copy()

    logits = model.forward(x)
    probabilities = model.predict_proba(x)
    predictions = np.argmax(probabilities, axis=1)

    confidence = np.max(probabilities, axis=1)

    # Overall classification metrics.
    metrics = {
        "samples": len(y),
        "parameters": model.count_parameters(),
        "loss": cross_entropy(logits, y),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_precision": float(
            precision_score(
                y,
                predictions,
                labels=np.arange(4),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y,
                predictions,
                labels=np.arange(4),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                labels=np.arange(4),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y,
                predictions,
                labels=np.arange(4),
                average="weighted",
                zero_division=0,
            )
        ),
    }

    report = classification_report(
        y,
        predictions,
        labels=np.arange(4),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    print("===== VALIDATION METRICS =====")
    print(json.dumps(metrics, indent=2))

    print("\n===== CLASSIFICATION REPORT =====")

    print(
        classification_report(
            y,
            predictions,
            labels=np.arange(4),
            target_names=LABELS,
            digits=4,
            zero_division=0,
        )
    )

    # Verify checkpoint reproducibility.
    previous = json.loads((output / "results.json").read_text())

    for metric in ("loss", "accuracy", "macro_f1"):
        assert np.isclose(
            metrics[metric],
            previous["best_validation"][metric],
            atol=1e-6,
        ), f"Checkpoint metric mismatch: {metric}"

    # Save metrics and per-class results.
    (output / "evaluation.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    pd.DataFrame(report).T.to_csv(output / "classification_report.csv")

    # Confusion matrix.
    matrix = confusion_matrix(y, predictions, labels=np.arange(4))

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    ).to_csv(output / "confusion_matrix.csv")

    print("===== CONFUSION MATRIX =====")
    print(matrix)

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(4), LABELS)
    ax.set_yticks(range(4), LABELS)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("NumPy MLP — Validation Confusion Matrix")

    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=("white" if matrix[i, j] > matrix.max() / 2 else "black"),
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        figures / "confusion_matrix.png",
        dpi=300,
    )

    plt.close(fig)

    # Learning curves.
    history = pd.read_csv(output / "history.csv")
    best_epoch = previous["best_epoch"]

    for metric in ("loss", "accuracy", "macro_f1"):
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            history["epoch"],
            history[f"train_{metric}"],
            label="Training",
        )

        ax.plot(
            history["epoch"],
            history[f"val_{metric}"],
            label="Validation",
        )

        ax.axvline(
            best_epoch,
            linestyle="--",
            color="gray",
            label=f"Best epoch: {best_epoch}",
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"NumPy MLP — {metric.replace('_', ' ').title()}")

        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            figures / f"{metric}_curve.png",
            dpi=300,
        )

        plt.close(fig)

    # Per-class F1 scores.
    fig, ax = plt.subplots(figsize=(7, 5))

    scores = [report[label]["f1-score"] for label in LABELS]

    bars = ax.bar(LABELS, scores)

    ax.bar_label(bars, fmt="%.3f")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class Validation F1")

    fig.tight_layout()

    fig.savefig(
        figures / "per_class_f1.png",
        dpi=300,
    )

    plt.close(fig)

    # Entity-level predictions and error analysis.
    names = np.array(LABELS)

    records = pd.DataFrame(
        {
            "document_id": document_ids,
            "entity_id": entity_ids,
            "actual_class": names[y],
            "predicted_class": names[predictions],
            "confidence": confidence,
            "correct": predictions == y,
        }
    )

    for index, label in enumerate(LABELS):
        records[f"probability_{label}"] = probabilities[:, index]

    records.to_csv(
        output / "validation_predictions.csv",
        index=False,
    )

    errors = records.loc[~records["correct"]].sort_values(
        "confidence",
        ascending=False,
    )

    errors.to_csv(
        output / "validation_errors.csv",
        index=False,
    )

    print("\n===== ERROR ANALYSIS =====")
    print(f"Correct predictions: {records['correct'].sum()}")
    print(f"Incorrect predictions: {len(errors)}")

    print(
        "Incorrect predictions with confidence >= 0.9:",
        int((errors["confidence"] >= 0.9).sum()),
    )

    print(
        "Mean confidence of correct predictions:",
        records.loc[records["correct"], "confidence"].mean(),
    )

    print(
        "Mean confidence of incorrect predictions:",
        errors["confidence"].mean(),
    )

    print("\nCheckpoint verification passed.")
    print(f"Evaluation artifacts saved: {output}")


if __name__ == "__main__":
    main()
