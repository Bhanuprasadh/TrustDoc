import numpy as np
import pandas as pd

from trustdoc.evaluation.calibration import (
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
    validate_prediction_inputs,
)
from trustdoc.schemas.evaluation import ReliabilityMetrics


def compute_risk_coverage(
    targets: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute coverage and selective risk across confidence thresholds."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y

    grid = thresholds if thresholds is not None else np.linspace(0.0, 1.0, 101)
    records: list[dict[str, float | int]] = []

    for threshold in grid:
        accepted = confidence >= threshold
        count = int(accepted.sum())
        coverage = count / len(y)
        risk = float(1.0 - correct[accepted].mean()) if count else np.nan
        records.append(
            {
                "threshold": float(threshold),
                "accepted": count,
                "coverage": coverage,
                "selective_risk": risk,
            }
        )

    return pd.DataFrame(records)


def compute_aurc(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Compute Area Under the Risk-Coverage Curve (AURC) sorted by confidence."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    confidence = probs.max(axis=1)
    errors = (probs.argmax(axis=1) != y).astype(np.float64)

    # Sort descending by confidence; break ties deterministically with stable sort.
    order = np.argsort(-confidence, kind="mergesort")
    sorted_errors = errors[order]

    n = len(y)
    cumulative_errors = np.cumsum(sorted_errors)
    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    risks = cumulative_errors / np.arange(1, n + 1, dtype=np.float64)

    # Standard discrete AURC: average selective risk over coverages 1/n .. 1.0
    return float(np.mean(risks) if len(coverages) == n else 0.0)


def risk_at_target_coverage(
    risk_coverage_df: pd.DataFrame,
    target_coverage: float,
) -> float | None:
    """Return selective risk at the lowest threshold meeting target_coverage."""
    if not 0.0 < target_coverage <= 1.0:
        raise ValueError("target_coverage must be in (0, 1]")

    eligible = risk_coverage_df.dropna(subset=["selective_risk"])
    eligible = eligible.loc[eligible["coverage"] >= target_coverage]
    if eligible.empty:
        return None

    # Highest threshold (smallest coverage >= target) minimizes risk when monotonic.
    row = eligible.sort_values(["coverage", "threshold"], ascending=[True, False]).iloc[0]
    return float(row["selective_risk"])


def compute_reliability_summary(
    targets: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
    high_conf_threshold: float = 0.9,
) -> tuple[ReliabilityMetrics, pd.DataFrame, pd.DataFrame]:
    """Compute calibration metrics, AURC, bin table, and risk-coverage curve."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y

    ece, calibration_bins = compute_ece(y, probs, n_bins=n_bins)
    brier = compute_multiclass_brier(y, probs)
    nll = compute_nll(y, probs)
    aurc = compute_aurc(y, probs)
    risk_coverage = compute_risk_coverage(y, probs)

    high_conf = confidence >= high_conf_threshold
    metrics = ReliabilityMetrics(
        samples=len(y),
        ece_10_bins=ece,
        multiclass_brier_score=brier,
        nll=nll,
        aurc=aurc,
        mean_confidence=float(confidence.mean()),
        accuracy=float(correct.mean()),
        high_confidence_predictions=int(high_conf.sum()),
        high_confidence_errors=int((high_conf & ~correct).sum()),
    )

    return metrics, calibration_bins, risk_coverage
