import numpy as np
import pandas as pd


def validate_prediction_inputs(
    targets: np.ndarray,
    probabilities: np.ndarray,
    atol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate 1D integer targets and 2D finite probability distributions."""
    y = np.asarray(targets)
    probs = np.asarray(probabilities, dtype=np.float64)

    if y.ndim != 1 or len(y) == 0:
        raise ValueError("Targets must be a non-empty 1D array")

    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Targets must be integers")

    if probs.ndim != 2 or len(probs) != len(y):
        raise ValueError("Probabilities must be a 2D array aligned with targets")

    if probs.shape[1] < 2:
        raise ValueError("Probabilities must contain at least two classes")

    if not np.isfinite(probs).all():
        raise ValueError("Probabilities must be finite")

    if np.any(probs < -atol) or np.any(probs > 1.0 + atol):
        raise ValueError("Probabilities must lie within [0, 1]")

    if not np.allclose(probs.sum(axis=1), 1.0, atol=atol):
        raise ValueError("Probabilities must sum to 1 along axis 1")

    if np.any(y < 0) or np.any(y >= probs.shape[1]):
        raise ValueError("Target class index out of range")

    return y, probs


def compute_nll(
    targets: np.ndarray,
    probabilities: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute mean negative log-likelihood from class probabilities."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    clipped = np.clip(probs, eps, 1.0)
    true_probs = clipped[np.arange(len(y)), y]
    return float(-np.mean(np.log(true_probs)))


def compute_multiclass_brier(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Compute multiclass Brier score across all classes."""
    y, probs = validate_prediction_inputs(targets, probabilities)
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(
    targets: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute top-label Expected Calibration Error using equal-width bins."""
    if n_bins <= 0:
        raise ValueError("Number of bins must be positive")

    y, probs = validate_prediction_inputs(targets, probabilities)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    records: list[dict[str, float | int]] = []
    ece = 0.0

    for index in range(n_bins):
        lower = float(bin_edges[index])
        upper = float(bin_edges[index + 1])

        if index == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(mask.sum())
        if count == 0:
            continue

        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        ece += (count / len(y)) * abs(accuracy - mean_confidence)

        records.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "accuracy": accuracy,
                "mean_confidence": mean_confidence,
            }
        )

    columns = ["lower", "upper", "count", "accuracy", "mean_confidence"]
    return float(ece), pd.DataFrame(records, columns=columns)
