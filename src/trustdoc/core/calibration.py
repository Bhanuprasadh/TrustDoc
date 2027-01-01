import numpy as np
from scipy.optimize import minimize_scalar


def compute_predictive_uncertainty(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """Compute max confidence, normalized predictive entropy, and top-2 margin."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("Probabilities must be a 2D array with >= 2 classes")

    clipped = np.clip(probs, 1e-12, 1.0)
    sorted_probs = np.sort(clipped, axis=1)
    max_prob = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    norm_entropy = entropy / np.log(probs.shape[1])

    return {
        "max_prob": max_prob,
        "margin": margin,
        "normalized_entropy": np.clip(norm_entropy, 0.0, 1.0),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def probabilities_to_logits(probabilities: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert probabilities to centered log-probabilities suitable for temperature scaling."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0)
    return np.log(probs)


class TemperatureScaler:
    """Post-hoc single-parameter temperature scaling fitted via NLL minimization."""

    def __init__(self, initial_temperature: float = 1.0):
        self.temperature = initial_temperature

    def fit(self, logits: np.ndarray, targets: np.ndarray) -> "TemperatureScaler":
        logits_arr = np.asarray(logits, dtype=np.float64)
        y = np.asarray(targets, dtype=np.int64)
        if logits_arr.ndim != 2 or len(logits_arr) != len(y) or len(y) == 0:
            raise ValueError("Invalid logits/targets for temperature scaling")

        def nll_objective(temp: float) -> float:
            scaled = _softmax(logits_arr / temp)
            clipped = np.clip(scaled[np.arange(len(y)), y], 1e-12, 1.0)
            return float(-np.mean(np.log(clipped)))

        result = minimize_scalar(
            nll_objective,
            bounds=(0.05, 10.0),
            method="bounded",
        )
        self.temperature = float(result.x)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        logits_arr = np.asarray(logits, dtype=np.float64)
        return _softmax(logits_arr / self.temperature)
