import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trustdoc.evaluation.plots import (
    plot_confusion_matrix,
    plot_per_class_f1,
    plot_reliability_diagram,
    plot_risk_coverage_curve,
)
from trustdoc.schemas.evaluation import ClassificationMetrics, ReliabilityMetrics


def save_classification_artifacts(
    output_dir: Path,
    metrics: ClassificationMetrics,
    report: dict[str, Any],
    matrix: np.ndarray,
    predictions: pd.DataFrame,
    labels: Sequence[str],
    write_evaluation_json: bool = True,
    generate_plots: bool = True,
    confusion_title: str = "Validation Confusion Matrix",
) -> None:
    """Persist classification metrics, reports, predictions, errors, and optional plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if write_evaluation_json:
        payload = metrics.model_dump(exclude_none=True)
        (output_dir / "evaluation.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    pd.DataFrame(report).T.to_csv(output_dir / "classification_report.csv")
    pd.DataFrame(matrix, index=list(labels), columns=list(labels)).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    errors = predictions.loc[~predictions["correct"]].sort_values(
        "confidence",
        ascending=False,
    )
    errors.to_csv(output_dir / "validation_errors.csv", index=False)

    if generate_plots:
        plot_confusion_matrix(
            matrix,
            labels,
            figures_dir / "confusion_matrix.png",
            title=confusion_title,
        )
        plot_per_class_f1(
            report,
            labels,
            figures_dir / "per_class_f1.png",
        )


def save_reliability_artifacts(
    output_dir: Path,
    metrics: ReliabilityMetrics,
    calibration_bins: pd.DataFrame,
    risk_coverage: pd.DataFrame,
    generate_plots: bool = True,
) -> None:
    """Persist reliability metrics, calibration bins, risk-coverage curve, and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    calibration_bins.to_csv(output_dir / "calibration_bins.csv", index=False)
    risk_coverage.to_csv(output_dir / "risk_coverage.csv", index=False)

    (output_dir / "reliability.json").write_text(
        json.dumps(metrics.model_dump(), indent=2),
        encoding="utf-8",
    )

    if generate_plots:
        plot_reliability_diagram(
            calibration_bins,
            metrics.ece_10_bins,
            figures_dir / "reliability_diagram.png",
        )
        plot_risk_coverage_curve(
            risk_coverage,
            figures_dir / "risk_coverage.png",
        )
