from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from trustdoc.evaluation.calibration import compute_nll, validate_prediction_inputs
from trustdoc.schemas.evaluation import ClassificationMetrics

FUNSD_LABELS: tuple[str, ...] = ("header", "question", "answer", "other")


def compute_classification_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str] = FUNSD_LABELS,
    parameters: int | None = None,
    loss_override: float | None = None,
) -> tuple[ClassificationMetrics, dict[str, Any], np.ndarray]:
    """Compute overall classification metrics, per-class report, and confusion matrix."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    if probs.shape[1] != len(labels):
        raise ValueError("Number of label names must match probability columns")

    label_indices = np.arange(len(labels))
    predictions = probs.argmax(axis=1)
    loss = float(loss_override) if loss_override is not None else compute_nll(y, probs)

    metrics = ClassificationMetrics(
        samples=len(y),
        loss=loss,
        accuracy=float(accuracy_score(y, predictions)),
        macro_precision=float(
            precision_score(
                y,
                predictions,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        macro_recall=float(
            recall_score(
                y,
                predictions,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        macro_f1=float(
            f1_score(
                y,
                predictions,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        weighted_f1=float(
            f1_score(
                y,
                predictions,
                labels=label_indices,
                average="weighted",
                zero_division=0,
            )
        ),
        parameters=parameters,
    )

    report = classification_report(
        y,
        predictions,
        labels=label_indices,
        target_names=list(labels),
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=label_indices,
    )

    return metrics, report, matrix


def build_prediction_frame(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: Sequence[str] = FUNSD_LABELS,
    document_ids: np.ndarray | Sequence[str] | None = None,
    entity_ids: np.ndarray | Sequence[int | str] | None = None,
) -> pd.DataFrame:
    """Create a tabular prediction record DataFrame with per-class probabilities."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    if probs.shape[1] != len(labels):
        raise ValueError("Number of label names must match probability columns")

    names = np.asarray(labels)
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)

    data: dict[str, Any] = {}
    if document_ids is not None:
        data["document_id"] = document_ids
    if entity_ids is not None:
        data["entity_id"] = entity_ids

    data.update(
        {
            "actual_class": names[y],
            "predicted_class": names[predictions],
            "confidence": confidence,
            "correct": predictions == y,
        }
    )

    frame = pd.DataFrame(data)
    for index, label in enumerate(labels):
        frame[f"probability_{label}"] = probs[:, index]

    return frame
